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
from orion.session_threads.body_change_fence import (
    FENCE_KEYS as FENCE_KEYS,
    parse_fence_body as _parse_fence_body,
    peel_body_change_fence as peel_body_change_fence,
)

log = logging.getLogger(__name__)

# Patch 1 cutoff (decision 11). A review turn before this instant is not owed a brief,
# same role as field notes' NOTES_BEGAN_AT. 2026-12-06 is the morning after the design
# lock, so nothing already in the session log is backfilled. The writer does not read
# this constant alone. It uses the later of this instant and BODY_CHANGE_REVIEW_NOT_BEFORE
# (review_cutoff in the durable-runs graph). An earlier env does not backfill. A later
# env wins. The preview test pins the default, the compose fallback, and this constant.
REVIEWS_BEGAN_AT = "2026-12-06T00:00:00+00:00"

LEDGER_FILE = "pr_review_briefs.jsonl"  # under $ORION_DIG_HOME/self/
LOCK_FILE = ".pr_review_briefs.lock"
DESIGN_PREFIX = "docs/superpowers/"
LABELS = ("pr_diff", "review_answer", "reflection")
FACTUAL_LABELS = ("pr_diff", "review_answer")
REFUSED_IMPACT_MAX = 1200
# organ: + 10 hex, the atlas id shape (field notes uses the same).
_ORGAN_ID = re.compile(r"\borgan:[0-9a-f]{10}\b")
_REF_JOINERS = frozenset({"and", "&"})
_TAG = re.compile(r"\[\s*(" + "|".join(LABELS) + r")\b([^\]]*)\]")


class ReviewBriefError(ValueError):
    pass


def parse_fence_body(inner: str) -> dict:
    """The five ``key: value`` lines. Same parser Hub peels with. Raises ``ReviewBriefError``."""
    try:
        return _parse_fence_body(inner)
    except ValueError as exc:
        raise ReviewBriefError(str(exc)) from exc


class BriefFlagsV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tooling_only: bool = False
    no_body_impact: bool = False
    docs_only: bool = False
    design_only: bool = False
    atlas_gap: bool = False
    # The live atlas could not be read. (none) organs is not "touches nothing."
    atlas_unavailable: bool = False
    unverifiable: bool = False
    empty_shell_risk: bool = False
    no_questions: bool = False
    fence_organs_rejected: bool = False
    # A peeled fence whose impact failed the claim check. The brief is a code record.
    claims_refused: bool = False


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
    # Why impact is null when a fence was peeled and then refused. Empty when nothing was refused.
    refusal_reason: str | None = None
    # True when the answer had a body_change fence, including one that wrote no impact line.
    # False on a code-only answer and on ledger lines written before this field (they load as no fence).
    had_fence: bool = False
    # Orion's impact words when they were refused. Not checked, never an impact. Kept so a
    # later fix can re-run the claim check, and so a reader sees what the review said (#4635).
    refused_impact: str | None = None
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
        # "and" or "&" between paths is a separator, not a file (issue #4635).
        refs = [r for r in re.split(r"[\s,;]+", m.group(2).lstrip(" :"))
                if r and r.lower() not in _REF_JOINERS]
        label = cast(Literal["pr_diff", "review_answer", "reflection"], m.group(1))
        out.append((label, refs, sentence))
    return out


def _bare_ref(ref: str) -> str:
    return re.sub(r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)$", "", ref.strip("`'\""))


def _file_ref_ok(ref: str, files: list[str]) -> bool:
    ref = _bare_ref(ref)
    return ref in files or (ref.endswith("/") and any(f.startswith(ref) for f in files))


def organ_bound_to_paths(
    organ_id: str,
    body_map: list[BodyMapEntryV1],
    cited_paths: list[str],
) -> bool:
    """An organ on the map, and, when the impact cites files, one of those files.

    An organ id that appears anywhere on the prompt map is not enough. Citing hub's organ
    next to only a new service's path is rejected. No cited path (impact NONE, or only
    ``review_answer``) keeps the map-membership check.
    """
    if not organ_allowed(organ_id, body_map):
        return False
    if not cited_paths:
        return True
    prefixes = [e.prefix for e in body_map if e.organ_id == organ_id and e.prefix]
    if not prefixes:
        return False
    for ref in cited_paths:
        path = _bare_ref(ref)
        for prefix in prefixes:
            if path == prefix.rstrip("/") or path.startswith(prefix):
                return True
    return False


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
    atlas_unavailable: bool = False,
) -> BodyChangeReviewBriefV1:
    """Build one brief, or refuse it.

    ``body_map`` is the prompt-time map. Fence organs are judged against it, and against the
    files the impact cites. A missing fence (``fence`` None) is a code-only brief. Organ ids
    the prompt did not show, or that do not own a cited path, set ``fence_organs_rejected``,
    force ``impact`` null, and drop the claims (decision 26). A claim-check failure after a
    peeled fence (bad tag, a path not in ``files``, reflection alone) does the same and sets
    ``claims_refused``: the brief is still written, as a code record, with ``refusal_reason``.
    A personal term, or a denylist that cannot be read, still refuses the write.
    ``atlas_unavailable`` means the live atlas could not be read. Then ``tooling_only`` and
    ``no_body_impact`` stay false, so ``(none)`` organs is not a calm judgement.
    """
    if not str(thread_id).strip() or not str(turn_id).strip():
        raise ReviewBriefError("thread_id and turn_id are required")
    had_fence = isinstance(fence, dict)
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
    claim_error: ReviewBriefError | None = None
    if impact:
        try:
            claims_in = parse_impact(impact)
        except ReviewBriefError as exc:
            claim_error = exc

    cited_paths = [ref for lab, refs, _ in (claims_in or []) if lab == "pr_diff" for ref in refs]

    def _organ_ok(oid: str) -> bool:
        # A parse failure has no path list. Membership is checked, and the parse error is kept.
        if claims_in is None:
            return organ_allowed(oid, body_map)
        return organ_bound_to_paths(oid, body_map, cited_paths)

    rejected = [oid for oid in _cited_organs(organs, impact) if not _organ_ok(oid)]
    if rejected:
        log.warning(
            "review_brief_fence_organs_rejected pr=%s turn_id=%s organs=%s",
            pr_number, turn_id, rejected,
        )
    if claim_error is None and impact is not None and claims_in is not None:
        try:
            _check_claims(claims_in, files)
        except ReviewBriefError as exc:
            claim_error = exc
    if claim_error is not None:
        log.warning(
            "review_brief_claims_refused pr=%s turn_id=%s reason=%s",
            pr_number, turn_id, claim_error,
        )

    reasons: list[str] = []
    if rejected:
        reasons.append("fence organs rejected: " + ", ".join(rejected[:5]))
    if claim_error is not None:
        reasons.append(str(claim_error))
    refused_impact: str | None = None
    if rejected or claim_error is not None:
        refused_impact = impact[:REFUSED_IMPACT_MAX] if impact else None
        impact = None
        claims_in = []
    elif impact is None:
        claims_in = []

    path_flags = flags_for_paths(files)
    touched = bool(body_map) or bool(write_body_map)
    gap = any(e.atlas_gap for e in body_map) or any(e.atlas_gap for e in (write_body_map or []))
    map_down = bool(atlas_unavailable)
    if map_down:
        tooling_only = False
        no_body_impact = False
    else:
        tooling_only = bool(files) and not touched and not path_flags.docs_only
        no_body_impact = not touched
    flags = BriefFlagsV1(
        tooling_only=tooling_only,
        no_body_impact=no_body_impact,
        docs_only=path_flags.docs_only,
        design_only=path_flags.design_only,
        atlas_gap=gap,
        atlas_unavailable=map_down,
        unverifiable=bool(fence.get("unverifiable")),
        empty_shell_risk=bool(fence.get("empty_shell_risk")),
        no_questions=no_questions,
        fence_organs_rejected=bool(rejected),
        claims_refused=claim_error is not None,
    )
    if impact is None:
        stored_impact = None
        claims: list[ClaimV1] = []
    else:
        stored_impact = " ".join(f"[{lab}] {sen}" for lab, _, sen in claims_in or [])
        claims = [ClaimV1(sentence_idx=i, label=lab, refs=list(refs))
                  for i, (lab, refs, _) in enumerate(claims_in or [])]
    written = written_at or _now()
    refusal = "; ".join(reasons)[:500] if reasons else None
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
        refusal_reason=refusal,
        had_fence=had_fence,
        refused_impact=refused_impact,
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


# --- field-note packet section (design section 4) -----------------------------------------------

EARLIER_REVIEW_TITLE = "Your earlier review of this change"
_EARLIER_IMPACT_CHARS = 160
_EARLIER_PRINT_BRIEFS = 3
_EARLIER_CHECK_CHARS = 120
_EARLIER_CHECK_MAX = 3


def earlier_review_section(records: list[BodyChangeReviewBriefV1], pr_number: int) -> dict:
    """Live briefs for one PR, oldest first. The first line for a turn is the live one.

    The field-note packet prints this. A brief for another PR is not included.
    """
    rows = [rec for rec in live(records).values() if rec.pr_number == pr_number]
    rows.sort(key=lambda rec: (rec.written_at, rec.round_index, rec.brief_id))
    return {
        "title": EARLIER_REVIEW_TITLE,
        "pr_number": pr_number,
        "briefs": [
            {
                "brief_id": rec.brief_id,
                "round_index": rec.round_index,
                "impact": rec.impact,
                "flags": rec.flags.model_dump(),
                "live_checks": list(rec.live_checks),
                "refusal_reason": rec.refusal_reason,
                "had_fence": rec.had_fence,
                "refused_impact": rec.refused_impact,
            }
            for rec in rows
        ],
    }


def _cut(text: str, limit: int) -> str:
    line = " ".join(str(text).split())
    if len(line) <= limit:
        return line
    return line[: limit - 1].rstrip() + "…"


def _earlier_impact_print(impact: str | None) -> str:
    """Short print. A long impact keeps its start and its end, so a closing caveat is not dropped."""
    if not impact or not str(impact).strip():
        return "code record"
    line = " ".join(str(impact).split())
    if len(line) <= _EARLIER_IMPACT_CHARS:
        return line
    keep = (_EARLIER_IMPACT_CHARS - 3) // 2
    return line[:keep].rstrip() + " … " + line[-keep:].lstrip()


def _brief_has_signal(brief: dict) -> bool:
    """True when the brief holds an impact, a flag, a live check, or a refusal.

    A row with none of those is a code record that said nothing. The print summarises those
    instead of inviting a note about a review that is not there.
    """
    impact = brief.get("impact")
    if impact and str(impact).strip():
        return True
    if any((brief.get("flags") or {}).values()):
        return True
    if brief.get("live_checks"):
        return True
    return bool(brief.get("refusal_reason"))


def _check_print(checks: list) -> str:
    if not checks:
        return "none"
    shown = [_cut(c, _EARLIER_CHECK_CHARS) for c in checks[:_EARLIER_CHECK_MAX]]
    text = "; ".join(shown)
    extra = len(checks) - len(shown)
    if extra:
        text += f" (+{extra} more)"
    return text


def earlier_review_lines(section: dict) -> list[str]:
    """The printout of :func:`earlier_review_section`. The packet file keeps the full impact.

    ``ledger_path`` and ``ledger_exists`` on the section name the file this read used. A missing
    file is not printed as "you never reviewed this".
    """
    lines = [section["title"]]
    path = section.get("ledger_path")
    exists = section.get("ledger_exists", True)
    if path and exists is False:
        lines.append(f"ledger missing: {path} (a missing file, not a review that said nothing)")
    elif path:
        lines.append(f"ledger: {path}")
    briefs = section.get("briefs") or []
    number = section["pr_number"]
    if not briefs:
        if path and exists is not False:
            lines.append(f"no earlier review brief for #{number} in {path}")
        else:
            lines.append(f"no earlier review brief for #{number}")
        return lines
    quiet = [b for b in briefs if not _brief_has_signal(b)]
    signal = [b for b in briefs if _brief_has_signal(b)]
    if quiet:
        noun = "brief" if len(quiet) == 1 else "briefs"
        ids = " ".join(b["brief_id"] for b in quiet)
        lines.append(f"{len(quiet)} earlier {noun}, no impact recorded: {ids}")
    extra = signal[_EARLIER_PRINT_BRIEFS:]
    for brief in signal[:_EARLIER_PRINT_BRIEFS]:
        on = [name for name, value in (brief.get("flags") or {}).items() if value]
        flags = ", ".join(on) if on else "none"
        mark = blank_impact_mark(
            brief.get("impact"), brief.get("refusal_reason"), brief.get("had_fence"))
        shown = mark if mark is not None else _earlier_impact_print(brief.get("impact"))
        lines.append(
            f"{brief['brief_id']}  round {brief.get('round_index')}  "
            f"impact: {shown}")
        lines.append(f"  flags: {flags}")
        lines.append(f"  live_checks: {_check_print(brief.get('live_checks') or [])}")
        if brief.get("refusal_reason"):
            lines.append(f"  reason: {_cut(brief['refusal_reason'], _EARLIER_IMPACT_CHARS)}")
        if brief.get("refused_impact"):
            lines.append(
                f"  refused words, not checked: {_earlier_impact_print(brief['refused_impact'])}")
    if extra:
        noun = "brief" if len(extra) == 1 else "briefs"
        lines.append(f"{len(extra)} more {noun} in the file")
    return lines


# --- field-note cites (issue #4636) --------------------------------------------------------------

DOUBT_FLAGS = ("unverifiable", "empty_shell_risk")


def blank_impact_mark(impact, refusal_reason, had_fence) -> str | None:
    """The three blank-impact phrases, or None when impact text is present.

    A stored reason is a refused claim. A fence with no reason is an impact line that was
    not written. No fence is an answer that never opened one. A fence Hub rejected is stored
    as no fence here: the parse text lives on the mirror ``reason`` column, which this ledger
    mark does not read.
    """
    if impact and str(impact).strip():
        return None
    reason = " ".join(str(refusal_reason or "").split())
    if reason:
        return f"a refused claim (reason: {reason})"
    if isinstance(had_fence, str):
        had = had_fence.strip().lower() in {"t", "true", "1"}
    else:
        had = bool(had_fence)
    if had:
        return "no impact line written"
    return "no review fence"


def cited_brief_marks(refs, records: list[BodyChangeReviewBriefV1]) -> list[str]:
    """One line per ``rb:`` id a field note cites: a doubt, a refused claim, a blank fence, or no fence.

    A later reader can tell those apart. A blank impact with a stored reason is a refused claim.
    A blank impact with a fence and no reason is an impact line Orion did not write.
    A blank impact with no fence is an answer that never opened the fence.
    """
    by_id = {rec.brief_id: rec for rec in live(records).values()}
    out = []
    for ref in dict.fromkeys(r for r in refs if str(r).startswith("rb:")):
        rec = by_id.get(ref)
        if rec is None:
            out.append(f"{ref}: cited review brief is not in the ledger now")
            continue
        doubts = [name for name in DOUBT_FLAGS if getattr(rec.flags, name)]
        mark = blank_impact_mark(rec.impact, rec.refusal_reason, rec.had_fence)
        if mark is not None:
            what = mark
        elif doubts:
            what = f"an earlier doubt before the merge ({', '.join(doubts)}), not a settled fact"
        else:
            what = "a review before the merge, no doubt flag"
        out.append(f"{ref}: {what}")
    return out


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
