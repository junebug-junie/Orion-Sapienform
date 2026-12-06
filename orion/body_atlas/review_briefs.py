"""PR review briefs: one ledger line per Orion review answer that carried a diff.

Spec: ``docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md``.
Code peels the ``body_change`` fence, checks organs against the prompt-time body map, and
appends ``$ORION_DIG_HOME/self/pr_review_briefs.jsonl``. Orion only writes the fenced words.

An append-only ledger, partitioned like the field notes. The lock file is
``.pr_review_briefs.lock`` (its own file, not the field-notes lock). One live brief per
``turn_id``. A second append of the same turn is a no-op and returns the brief already
stored. V1 has no ``supersedes`` (decision 30).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from orion.body_atlas.field_notes import BodyMapEntryV1

log = logging.getLogger(__name__)

# Patch 1 cutoff (decision 11). A review turn before this instant is not owed a brief,
# same role as field notes' NOTES_BEGAN_AT. 2026-12-06 is the morning after the design
# lock, so nothing already in the session log is backfilled. When the durable-runs env
# BODY_CHANGE_REVIEW_NOT_BEFORE lands, it must use this same instant.
REVIEWS_BEGAN_AT = "2026-12-06T00:00:00+00:00"

LEDGER_FILE = "pr_review_briefs.jsonl"  # under $ORION_DIG_HOME/self/
LOCK_FILE = ".pr_review_briefs.lock"
DESIGN_PREFIX = "docs/superpowers/"
LABELS = ("pr_diff", "review_answer", "reflection")
FACTUAL_LABELS = ("pr_diff", "review_answer")
FENCE_KEYS = ("impact", "organs", "unverifiable", "empty_shell_risk", "live_checks")
# organ: + 10 hex, the atlas id shape (field notes uses the same).
_ORGAN_ID = re.compile(r"\borgan:[0-9a-f]{10}\b")
_TAG = re.compile(r"\[\s*(" + "|".join(LABELS) + r")\b([^\]]*)\]")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


class ReviewBriefError(ValueError):
    pass


class BriefFlagsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tooling_only: bool = False
    no_body_impact: bool = False
    docs_only: bool = False
    design_only: bool = False
    atlas_gap: bool = False
    unverifiable: bool = False
    empty_shell_risk: bool = False
    no_questions: bool = False
    fence_organs_rejected: bool = False


class ClaimV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sentence_idx: int
    label: Literal["pr_diff", "review_answer", "reflection"]
    refs: list[str] = Field(default_factory=list)


class BodyChangeReviewBriefV1(BaseModel):
    """One ledger line. ``impact`` is None for a code record (no Orion body-change words)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["body_change_review_brief.v1"] = "body_change_review_brief.v1"
    brief_id: str
    pr_number: int
    thread_id: str
    turn_id: str
    round_index: int
    written_at: str
    correlation_id: str | None = None
    roundup_id: str | None = None
    # Prompt-time map the fence was judged against (decision 28).
    body_map: list[BodyMapEntryV1]
    flags: BriefFlagsV1
    impact: str | None = None
    live_checks: list[str] = Field(default_factory=list)
    claims: list[ClaimV1] = Field(default_factory=list)
    mapped_head_sha: str  # prompt-time head the map was built from
    write_body_map: list[BodyMapEntryV1] | None = None  # write-time map, when the writer has one
    files: list[str] = Field(default_factory=list)  # full PR file list the pr_diff refs were checked against


# --- ids and paths -------------------------------------------------------------------------------

def brief_id_for(pr_number: int, turn_id: str) -> str:
    """Stable id. A retry of the same turn hashes the same, so the append no-op finds it."""
    digest = hashlib.sha1(turn_id.encode("utf-8")).hexdigest()[:10]
    return f"rb:{pr_number}:{digest}"


def ledger_path(self_dir: Path | str) -> Path:
    """The ledger inside a ``self/`` directory."""
    return Path(self_dir) / LEDGER_FILE


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- fence ---------------------------------------------------------------------------------------

class _Fence:
    def __init__(self, start: int, end: int, info: str, inner: str):
        self.start = start
        self.end = end
        self.info = info
        self.inner = inner


def _closed_fences(text: str) -> list[_Fence]:
    """Closed markdown fences. Same pairing as Hub: the close line is only the fence marks.

    An opening line that never gets that close is left out (an unclosed fence is missing).
    """
    lines = text.split("\n")
    out: list[_Fence] = []
    start: int | None = None
    mark = ""
    info = ""
    for i, line in enumerate(lines):
        m = _FENCE_RE.match(line)
        if m and start is None:
            start, mark, info = i, m.group(1), m.group(2).strip()
        elif (m and start is not None and m.group(1)[0] == mark[0] and len(m.group(1)) >= len(mark)
              and not m.group(2).strip()):
            inner = "\n".join(lines[start + 1:i])
            out.append(_Fence(start, i, info, inner))
            start = None
    return out


def peel_body_change_fence(text: str) -> tuple[str, dict | None]:
    """Cut the one closed fence whose info string is exactly ``body_change``.

    Returns ``(remainder, parsed)``. Other fences stay in the remainder as prose. Zero closed
    ``body_change`` fences, or more than one, leaves the text unchanged and returns None (an
    unclosed fence counts as none). A closed fence whose inside is not the five keys is still
    cut, and parsed is None: the fence must not leak into the no-questions check or the PR comment.
    """
    raw = str(text or "")
    norm = raw.replace("\r\n", "\n").replace("\r", "\n")
    chosen = [f for f in _closed_fences(norm) if f.info == "body_change"]
    if len(chosen) != 1:
        return raw, None
    fence = chosen[0]
    try:
        parsed: dict | None = parse_fence_body(fence.inner)
    except ReviewBriefError:
        parsed = None
    lines = norm.split("\n")
    remainder = "\n".join(lines[:fence.start] + lines[fence.end + 1:])
    return remainder, parsed


def _yes_no(value: str, key: str) -> bool:
    low = value.strip().lower()
    if low == "yes":
        return True
    if low == "no":
        return False
    raise ReviewBriefError(f"{key} must be yes or no")


def _none_or_text(value: str) -> str | None:
    if value.strip().upper() == "NONE":
        return None
    if not value.strip():
        raise ReviewBriefError("impact is empty")
    return value.strip()


def _none_or_list(value: str, *, sep: str, key: str) -> list[str]:
    if value.strip().upper() == "NONE":
        return []
    parts = [p.strip() for p in value.split(sep) if p.strip()]
    if not parts:
        raise ReviewBriefError(f"{key} is empty")
    return parts


def parse_fence_body(inner: str) -> dict:
    """The five ``key: value`` lines. ``NONE`` becomes None or an empty list. yes/no become bools."""
    found: dict[str, str] = {}
    for raw in inner.splitlines():
        line = raw.strip()
        if not line:
            continue
        if ":" not in line:
            raise ReviewBriefError("a fence line must be key: value")
        key, _, value = line.partition(":")
        key = key.strip()
        if key not in FENCE_KEYS:
            raise ReviewBriefError(f"unknown fence key {key}")
        if key in found:
            raise ReviewBriefError(f"duplicate fence key {key}")
        found[key] = value.strip()
    missing = [k for k in FENCE_KEYS if k not in found]
    if missing:
        raise ReviewBriefError("fence is missing " + ", ".join(missing))
    return {
        "impact": _none_or_text(found["impact"]),
        "organs": _none_or_list(found["organs"], sep=",", key="organs"),
        "unverifiable": _yes_no(found["unverifiable"], "unverifiable"),
        "empty_shell_risk": _yes_no(found["empty_shell_risk"], "empty_shell_risk"),
        "live_checks": _none_or_list(found["live_checks"], sep=";", key="live_checks"),
    }


# --- flags ---------------------------------------------------------------------------------------

def _is_doc(path: str) -> bool:
    """Same notion of a doc path as the field-note flags."""
    return path.startswith("docs/") or path.endswith((".md", ".rst"))


def coerce_body_map(raw: list | None) -> list[BodyMapEntryV1]:
    """Dicts or entries, as the map model. Callers outside the atlas use this and do not import the field-note module."""
    out: list[BodyMapEntryV1] = []
    for item in raw or []:
        if isinstance(item, BodyMapEntryV1):
            out.append(item)
        else:
            out.append(BodyMapEntryV1.model_validate(item))
    return out


def flags_for_paths(paths: list[str]) -> BriefFlagsV1:
    """``docs_only`` when every path is a doc. ``design_only`` when every path is under ``docs/superpowers/``."""
    docs_only = bool(paths) and all(_is_doc(p) for p in paths)
    design_only = bool(paths) and all(p.startswith(DESIGN_PREFIX) for p in paths)
    return BriefFlagsV1(docs_only=docs_only, design_only=design_only)


# --- organs and claims ---------------------------------------------------------------------------

def organ_allowed(organ_id: str, body_map: list[BodyMapEntryV1]) -> bool:
    """True when ``organ_id`` is an organ on the prompt-time map.

    An ``atlas_gap`` entry authorizes only its own ``organ_id`` (that group). A gap entry
    with no organ id authorizes none. It does not cover an organ of another group, or an
    organ of no group (decision 27). An id the prompt did not show is rejected (decision 28).
    """
    owned = {e.organ_id for e in body_map if e.organ_id}
    if organ_id in owned:
        return True
    # A gap flag on a neighboring group is not a yes. Its own organ, when it has one, is
    # already in ``owned``.
    return False


def parse_impact(
    text: str,
) -> list[tuple[Literal["pr_diff", "review_answer", "reflection"], list[str], str]]:
    """``[(label, inline refs, sentence)]``. Every sentence starts with a label tag."""
    text = " ".join(text.split())
    tags = list(_TAG.finditer(text))
    if not tags or text[:tags[0].start()].strip():
        raise ReviewBriefError(
            "every impact sentence carries a label: start it with [pr_diff], [review_answer] or [reflection]")
    out = []
    for i, m in enumerate(tags):
        end = tags[i + 1].start() if i + 1 < len(tags) else len(text)
        sentence = text[m.end():end].strip()
        if not sentence:
            raise ReviewBriefError(f"label [{m.group(1)}] has no sentence after it")
        refs = [r for r in re.split(r"[\s,;]+", m.group(2).lstrip(" :")) if r]
        label = cast(Literal["pr_diff", "review_answer", "reflection"], m.group(1))
        out.append((label, refs, sentence))
    return out


def _file_ref_ok(ref: str, files: list[str]) -> bool:
    ref = re.sub(r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)$", "", ref.strip("`'\""))
    return ref in files or (ref.endswith("/") and any(f.startswith(ref) for f in files))


def _cited_organs(fence_organs: list[str], impact: str | None) -> list[str]:
    found: list[str] = []
    for oid in fence_organs:
        if oid not in found:
            found.append(oid)
    if impact:
        for oid in _ORGAN_ID.findall(impact.lower()):
            if oid not in found:
                found.append(oid)
    return found


def _check_claims(
    claims_in: list[tuple[Literal["pr_diff", "review_answer", "reflection"], list[str], str]],
    files: list[str],
) -> None:
    if not 1 <= len(claims_in) <= 3:
        raise ReviewBriefError(f"impact is 1-3 sentences, got {len(claims_in)}")
    if not any(lab in FACTUAL_LABELS for lab, _, _ in claims_in):
        raise ReviewBriefError(
            "a non-null impact needs a factual label ([pr_diff] or [review_answer]); reflection alone cannot pass")
    bad: list[str] = []
    for lab, refs, _ in claims_in:
        if lab != "pr_diff":
            continue
        if not refs:
            raise ReviewBriefError("a [pr_diff] sentence names a file this PR changed")
        bad.extend(r for r in refs if not _file_ref_ok(r, files))
    if bad:
        raise ReviewBriefError("pr_diff refs must be files from this PR; not: " + ", ".join(bad[:5]))


def _personal_terms_ok(text: str, denylist: set[str] | None) -> None:
    from orion.privacy.personal_terms import line_hits

    if denylist is None:
        raise ReviewBriefError(
            "the personal-terms list could not be read, so the brief cannot be checked; not saved")
    if text and line_hits(text, denylist):
        raise ReviewBriefError(
            "the brief holds a personal term from the privacy denylist; say it by role "
            "(e.g. 'a friend of Juniper') and write again")


def validate_and_build_brief(
    *,
    pr_number: int,
    thread_id: str,
    turn_id: str,
    round_index: int,
    body_map: list[BodyMapEntryV1],
    files: list[str],
    mapped_head_sha: str,
    denylist: set[str] | None,
    fence: dict | None = None,
    correlation_id: str | None = None,
    roundup_id: str | None = None,
    write_body_map: list[BodyMapEntryV1] | None = None,
    no_questions: bool = False,
    written_at: str | None = None,
) -> BodyChangeReviewBriefV1:
    """Build one brief, or refuse it.

    ``body_map`` is the prompt-time map. Fence organs are judged against it. A missing fence
    (``fence`` None) is a code-only brief. Organ ids the prompt did not show, and that the
    narrow atlas-gap rule does not cover, set ``fence_organs_rejected``, force ``impact`` null,
    and drop the claims (decision 26). A non-null impact must carry a factual label, and every
    ``pr_diff`` ref must be a file from ``files``. ``denylist`` None refuses the write.
    """
    if not str(thread_id).strip() or not str(turn_id).strip():
        raise ReviewBriefError("thread_id and turn_id are required")
    fence = fence or {}
    impact = fence.get("impact")
    if isinstance(impact, str) and impact.strip().upper() == "NONE":
        impact = None
    elif isinstance(impact, str):
        impact = impact.strip()
    organs = list(fence.get("organs") or [])
    live_checks = list(fence.get("live_checks") or [])
    scanned = "\n".join([impact or "", *live_checks])
    _personal_terms_ok(scanned, denylist)

    claims_in: list[tuple[Literal["pr_diff", "review_answer", "reflection"], list[str], str]] | None = None
    parse_error: ReviewBriefError | None = None
    if impact:
        try:
            claims_in = parse_impact(impact)
        except ReviewBriefError as exc:
            parse_error = exc

    rejected = [oid for oid in _cited_organs(organs, impact) if not organ_allowed(oid, body_map)]
    if rejected:
        log.warning(
            "review_brief_fence_organs_rejected pr=%s turn_id=%s organs=%s",
            pr_number, turn_id, rejected,
        )
        impact = None
        claims_in = []
    elif parse_error is not None:
        raise parse_error
    elif impact is not None:
        assert claims_in is not None
        _check_claims(claims_in, files)
    else:
        claims_in = []

    path_flags = flags_for_paths(files)
    touched = bool(body_map) or bool(write_body_map)
    gap = any(e.atlas_gap for e in body_map) or any(e.atlas_gap for e in (write_body_map or []))
    flags = BriefFlagsV1(
        tooling_only=bool(files) and not touched and not path_flags.docs_only,
        no_body_impact=not touched,
        docs_only=path_flags.docs_only,
        design_only=path_flags.design_only,
        atlas_gap=gap,
        unverifiable=bool(fence.get("unverifiable")),
        empty_shell_risk=bool(fence.get("empty_shell_risk")),
        no_questions=no_questions,
        fence_organs_rejected=bool(rejected),
    )
    if impact is None:
        stored_impact = None
        claims: list[ClaimV1] = []
    else:
        stored_impact = " ".join(f"[{lab}] {sen}" for lab, _, sen in claims_in or [])
        claims = [ClaimV1(sentence_idx=i, label=lab, refs=list(refs))
                  for i, (lab, refs, _) in enumerate(claims_in or [])]
    written = written_at or _now()
    return BodyChangeReviewBriefV1(
        brief_id=brief_id_for(pr_number, turn_id),
        pr_number=pr_number,
        thread_id=thread_id,
        turn_id=turn_id,
        round_index=round_index,
        written_at=written,
        correlation_id=correlation_id,
        roundup_id=roundup_id,
        body_map=list(body_map),
        flags=flags,
        impact=stored_impact,
        live_checks=live_checks,
        claims=claims,
        mapped_head_sha=mapped_head_sha,
        write_body_map=list(write_body_map) if write_body_map is not None else None,
        files=list(files),
    )


# --- ledger --------------------------------------------------------------------------------------

def _parse_records(text: str) -> tuple[list[BodyChangeReviewBriefV1], int]:
    records: list[BodyChangeReviewBriefV1] = []
    skipped = 0
    known = set(BodyChangeReviewBriefV1.model_fields)
    for ln in text.splitlines():
        if not ln.strip():
            continue
        try:
            raw = json.loads(ln)
            records.append(BodyChangeReviewBriefV1.model_validate({k: v for k, v in raw.items() if k in known}))
        except (ValueError, AttributeError, ValidationError, TypeError):
            skipped += 1
    return records, skipped


def load(path: Path) -> tuple[list[BodyChangeReviewBriefV1], int]:
    """Records in file order, and how many lines could not be read (never fatal)."""
    if not path.exists():
        return [], 0
    return _parse_records(path.read_text(encoding="utf-8"))


def live(records: list[BodyChangeReviewBriefV1]) -> dict[str, BodyChangeReviewBriefV1]:
    """``turn_id`` -> the live brief. The first line for a turn wins. There is no supersede."""
    out: dict[str, BodyChangeReviewBriefV1] = {}
    for rec in records:
        if rec.turn_id not in out:
            out[rec.turn_id] = rec
    return out


def append(path: Path, rec: BodyChangeReviewBriefV1) -> BodyChangeReviewBriefV1:
    """Append ``rec``, or return the live brief already stored for its ``turn_id``.

    The check and the write hold the ledger file, so two retries cannot both append.
    Safe to call while ``ledger_lock`` is held: that lock is a different file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.seek(0)
            records, _skipped = _parse_records(fh.read())
            existing = live(records).get(rec.turn_id)
            if existing is not None:
                return existing
            fh.write(rec.model_dump_json() + "\n")
            return rec
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextmanager
def ledger_lock(path: Path):
    """Hold this while a writer loads and appends. The lock file is ``.pr_review_briefs.lock``."""
    path = Path(path)
    lock = path.parent / LOCK_FILE
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
