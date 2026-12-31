"""Append-only records, guards, prediction-service bets, and stats for Orion's map and ways.

Spec: docs/superpowers/specs/2026-12-28-orion-map-and-ways-design.md (sections 2, 5, 6, 7, 9, 10).
Files (all inside wiki_root, no new Postgres table):
  - .about.jsonl   : page -> external ref ties (waiting=True when added on a marked turn)
  - .ways.jsonl    : offered / used / skipped / went / unanswered / silent_in_review / could_not_answer / rested / unrested / wrong events
  - .clears.jsonl  : Juniper's one-click version clears in Hub
  - .map_prefs.json: Orion's own quiet/speak toggle
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from orion.schemas.orion_pursuit import names_a_person

ENV_WAYS = "ORION_WAYS_ENABLED"
ENV_MAP_REMINDER = "ORION_MAP_REMINDER_ENABLED"
ENV_MAP_SITTING = "ORION_MAP_SITTING_ENABLED"
PREDICTION_URL_ENV = "ORION_PREDICTION_URL"
DEFAULT_PREDICTION_URL = "http://orion-athena-prediction:8132"
WAY_DOMAIN = "mind:ways"
WAY_BODY = "mind"
WAY_TOPICS: frozenset[str] = frozenset({"thing", "question", "making", "how-i-am"})
JUNIPER_PRIOR = {"successes": 3.0, "failures": 0.0}
USE_EXPIRES_AFTER = timedelta(days=14)
# Any of these in the same turn closes an offer. A turn with an offer and none of them is still running, or was killed.
OFFER_CLOSING_EVENTS = frozenset({"used", "skipped", "unanswered", "silent_in_review", "could_not_answer"})

# Outcome refs that grade Orion on Juniper's reaction, merge, or review (section 5 & check 11).
_REFUSED_OUTCOME_PREFIXES = (
    "chat:",
    "chat_turn:",
    "chat_message:",
    "juniper_chat",
    "person:",
    "silence:",
    "pr_merge:",
    "pr_review:",
    "pr_approval:",
    "merge:",
    "review:",
)
_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@-]{1,180}")


class WaysError(Exception):
    pass


def _env_flag(key: str, environ: dict | None = None, *, default: bool = True) -> bool:
    env = os.environ if environ is None else environ
    raw = env.get(key)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off", "")


def ways_enabled(environ: dict | None = None) -> bool:
    return _env_flag(ENV_WAYS, environ, default=True)


def map_reminder_enabled(environ: dict | None = None) -> bool:
    return ways_enabled(environ) and _env_flag(ENV_MAP_REMINDER, environ, default=True)


def map_sitting_enabled(environ: dict | None = None) -> bool:
    """The weekly question only. The reminder lines go on without it; the list itself (`wiki map sitting`) stays."""
    return map_reminder_enabled(environ) and _env_flag(ENV_MAP_SITTING, environ, default=True)


def way_skill_id(slug: str) -> str:
    """Deterministic <=32-char skill id for prediction_action_bet (never collides with Zelda)."""
    return "way_" + hashlib.sha256(slug.encode("utf-8")).hexdigest()[:12]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                out.append(row)
        except ValueError:
            continue
    return out


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


# --- quiet / speak preference -------------------------------------------------------------------

def is_map_quiet(root: Path) -> bool:
    p = root / ".map_prefs.json"
    if not p.is_file():
        return False
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("quiet"))
    except (OSError, ValueError):
        return False


def set_map_quiet(root: Path, quiet: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".map_prefs.json").write_text(json.dumps({"quiet": bool(quiet)}, indent=2) + "\n", encoding="utf-8")


# --- Juniper's one-click clears in Hub ----------------------------------------------------------

CLEARS_FILE_ENV = "ORION_WIKI_CLEARS_FILE"


def clears_path(root: Path, environ: dict | None = None) -> Path | None:
    """Path to Juniper's one-click clears file. MUST be configured via ORION_WIKI_CLEARS_FILE
    outside Orion's writable wiki folder; never defaults inside wiki/ so Orion cannot self-clear."""
    env = os.environ if environ is None else environ
    override = (env.get(CLEARS_FILE_ENV) or "").strip()
    return Path(override) if override else None


def clears_status(root: Path, environ: dict | None = None) -> tuple[str, str]:
    """('ok' | 'unconfigured' | 'unreadable', path_str) for Juniper's clears registry.

    Reports 'unreadable' when ORION_WIKI_CLEARS_FILE is configured but its parent directory is
    not mounted or the file cannot be read, so `wiki map` says so out loud instead of looking
    like zero clears. 'ok' with no file is what "she has cleared nothing" looks like, and also what an empty folder from a
    wrong host path looks like, so it proves nothing by itself: say ``clears_seen`` beside it.
    """
    path = clears_path(root, environ)
    if path is None:
        return ("unconfigured", "")
    if path.is_file():
        try:
            path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ("unreadable", str(path))
        return ("ok", str(path))
    if path.parent.is_dir():
        return ("ok", str(path))
    return ("unreadable", str(path))


def clears_seen(root: Path, environ: dict | None = None) -> dict[str, Any]:
    """What was really read: is there a file, and how many versions she cleared. Only a number above 0 proves that a clear arrived."""
    path = clears_path(root, environ)
    return {"file": bool(path and path.is_file()), "versions": len(cleared_versions(root, environ))}


def cleared_versions(root: Path, environ: dict | None = None) -> set[tuple[str, int]]:
    path = clears_path(root, environ)
    if path is None:
        return set()
    out: set[tuple[str, int]] = set()
    for row in _read_jsonl(path):
        slug = row.get("slug")
        ver = row.get("version")
        if isinstance(slug, str) and isinstance(ver, int):
            out.add((slug, ver))
    return out


def record_clear(root: Path, slug: str, version: int, *, cleared_by: str = "juniper", environ: dict | None = None) -> dict[str, Any]:
    path = clears_path(root, environ)
    if path is None:
        raise WaysError("ORION_WIKI_CLEARS_FILE is not configured")
    row = {"slug": slug, "version": int(version), "cleared_by": cleared_by, "at": _utc_now()}
    _append_jsonl(path, row)
    return row


# --- .about.jsonl (page -> external ref ties) ---------------------------------------------------

# A file that every checkout of this repo has and no other repo does (Orion's own projects are git checkouts too).
_REPO_MARK = Path("orion") / "schemas" / "registry.py"


def checkout_relative(path: str) -> str | None:
    """``orion/x.py`` for a file in any checkout of this repo, whatever its folder is called. None outside one.
    Orion works in many checkouts (``repo``, ``repo-*``, ``wt/*``), and a tie to a file means the file, not one copy of it."""
    if not path.startswith("/"):
        return None
    p = Path(os.path.normpath(path))
    try:
        for folder in p.parents:
            if (folder / ".git").exists():  # a folder in a clone, a file in a worktree
                return p.relative_to(folder).as_posix() if (folder / _REPO_MARK).is_file() else None
    except (OSError, ValueError):  # a name too long, a null byte: whatever a model put there. This runs inside the turn's own loop.
        pass
    return None


def same_file_ref(ref: str) -> str:
    """A ``file:`` ref in the form that every checkout shares; any other ref as it is."""
    rel = checkout_relative(ref[len("file:"):]) if ref.startswith("file:") else None
    return f"file:{rel}" if rel else ref


def check_about_ref(ref: str) -> str:
    clean = same_file_ref((ref or "").strip())
    if not clean or not _REF_RE.fullmatch(clean):
        raise WaysError(f"bad ref {ref!r}: use exact ref form like pr:123, pursuit:pursuit_..., file:path, table:name")
    if names_a_person(clean) or clean.lower().startswith("person:"):
        raise WaysError(f"refused: a page cannot be tied to a person ({clean})")
    return clean


def add_about(root: Path, slug: str, refs: Iterable[str], *, turn_id: str, marked_turn: bool = False) -> list[dict[str, Any]]:
    written: list[dict[str, Any]] = []
    for ref in refs:
        clean = check_about_ref(ref)
        row = {
            "id": f"ab_{uuid.uuid4().hex[:10]}",
            "slug": slug,
            "ref": clean,
            "turn_id": turn_id,
            "at": _utc_now(),
            "waiting": bool(marked_turn),
        }
        _append_jsonl(root / ".about.jsonl", row)
        written.append(row)
    return written


def approve_waiting_about(root: Path, *, turn_id: str, slug: str | None = None) -> list[dict[str, Any]]:
    """Place waiting ties from marked turns when called from a clean turn."""
    rows = _read_jsonl(root / ".about.jsonl")
    approved_ids = {r.get("approves_id") for r in rows if r.get("approves_id")}
    placed: list[dict[str, Any]] = []
    for r in rows:
        if not r.get("waiting") or r.get("id") in approved_ids:
            continue
        if slug and r.get("slug") != slug:
            continue
        row = {
            "id": f"ab_{uuid.uuid4().hex[:10]}",
            "approves_id": r["id"],
            "slug": r["slug"],
            "ref": r["ref"],
            "turn_id": turn_id,
            "at": _utc_now(),
            "waiting": False,
        }
        _append_jsonl(root / ".about.jsonl", row)
        placed.append(row)
    return placed


def active_about_ties(root: Path) -> list[dict[str, Any]]:
    """Only active (non-waiting) ties."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for r in _read_jsonl(root / ".about.jsonl"):
        if r.get("waiting"):
            continue
        key = (str(r.get("slug") or ""), str(r.get("ref") or ""))
        if key[0] and key[1] and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def waiting_about_ties(root: Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(root / ".about.jsonl")
    approved_ids = {r.get("approves_id") for r in rows if r.get("approves_id")}
    return [r for r in rows if r.get("waiting") and r.get("id") not in approved_ids]


# --- Outcome refusal & prediction service client ------------------------------------------------

def is_refused_outcome_ref(ref: str | None) -> str | None:
    """Return a plain reason if --ref grades Orion on Juniper's reaction, merge, or review."""
    if not ref:
        return None
    low = ref.strip().lower()
    for prefix in _REFUSED_OUTCOME_PREFIXES:
        if low.startswith(prefix) or low == prefix.rstrip(":"):
            return f"refused: Juniper's chat, silence, merge, or review is never an outcome ({ref})"
    if names_a_person(ref):
        return f"refused: a person is never an outcome ({ref})"
    return None


def _prediction_url(environ: dict | None = None) -> str:
    env = os.environ if environ is None else environ
    return (env.get(PREDICTION_URL_ENV) or DEFAULT_PREDICTION_URL).strip().rstrip("/")


def _http_json(method: str, url: str, body: dict[str, Any] | None = None, *, timeout: float = 10.0) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 -- fixed internal URL
        return json.loads(resp.read().decode("utf-8"))


def check_prediction_supports_mind(
    *,
    environ: dict | None = None,
    http_call: Callable[..., Any] | None = None,
) -> None:
    """Refuse `wiki way use` when orion-prediction does not yet know body='mind' (Check 14)."""
    call = http_call or _http_json
    url = f"{_prediction_url(environ)}/health"
    try:
        health = call("GET", url)
    except Exception as exc:  # noqa: BLE001
        raise WaysError(f"cannot reach prediction service ({url}): {exc}") from exc
    ab = (health or {}).get("action_bets") if isinstance(health, dict) else None
    bodies = (ab or {}).get("supported_bodies") if isinstance(ab, dict) else None
    if not isinstance(bodies, list) or WAY_BODY not in bodies:
        raise WaysError("prediction service does not support body='mind' yet; deploy it before using ways")


def place_way_bet(
    *,
    slug: str,
    spot: str,
    surface: str,
    expect: str,
    turn_id: str,
    from_juniper: bool = False,
    prompted: bool = False,
    environ: dict | None = None,
    http_call: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Place a bet in prediction_action_bet BEFORE the act (Check 8 & 14)."""
    check_prediction_supports_mind(environ=environ, http_call=http_call)
    call = http_call or _http_json
    bet_id = f"waybet_{uuid.uuid4().hex[:14]}"
    payload: dict[str, Any] = {
        "bet_id": bet_id,
        "domain": WAY_DOMAIN,
        "body": WAY_BODY,
        "skill": way_skill_id(slug),
        "context": {"spot": spot or "general"},
        "place": None,
        "action": {"slug": slug, "surface": surface, "expect": expect[:240], "turn_id": turn_id},
        "session_id": turn_id,
        "prompted": bool(prompted),
    }
    if from_juniper:
        payload["prior"] = dict(JUNIPER_PRIOR)
    return call("POST", f"{_prediction_url(environ)}/action-bets", payload)


def settle_way_bet(
    *,
    bet_id: str,
    outcome: str,
    ref: str | None = None,
    settled_by: str = "orion",
    environ: dict | None = None,
    http_call: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    call = http_call or _http_json
    result_map = {"worked": "success", "did-not": "failure", "did_not": "failure", "cannot-tell": "void", "cannot_tell": "void"}
    if outcome not in result_map:
        raise WaysError(f"outcome must be worked, did-not, or cannot-tell (got {outcome!r})")
    payload = {
        "result": result_map[outcome],
        "outcome": outcome,
        "detail": {"ref": ref} if ref else {},
        "settled_by": "code" if settled_by == "code" else "orion",
    }
    return call("POST", f"{_prediction_url(environ)}/action-bets/{bet_id}/settle", payload)


# --- .ways.jsonl events & stats -----------------------------------------------------------------

def append_way_event(root: Path, event: str, slug: str, *, turn_id: str, **fields: Any) -> dict[str, Any]:
    row = {
        "id": f"wev_{uuid.uuid4().hex[:10]}",
        "event": event,
        "slug": slug,
        "turn_id": turn_id,
        "at": _utc_now(),
        **{k: v for k, v in fields.items() if v is not None},
    }
    _append_jsonl(root / ".ways.jsonl", row)
    return row


def way_events(root: Path, slug: str | None = None) -> list[dict[str, Any]]:
    rows = _read_jsonl(root / ".ways.jsonl")
    return [r for r in rows if slug is None or r.get("slug") == slug]


def is_way_rested(root: Path, slug: str) -> bool:
    rested = False
    for r in way_events(root, slug):
        if r.get("event") == "rested":
            rested = True
        elif r.get("event") == "unrested":
            rested = False
    return rested


def open_uses_for_way(root: Path, slug: str, *, turn_id: str | None = None) -> list[dict[str, Any]]:
    rows = way_events(root, slug)
    settled_bets = {r.get("bet_id") for r in rows if r.get("event") == "went" and r.get("bet_id")}
    out = [r for r in rows if r.get("event") == "used" and r.get("bet_id") and r.get("bet_id") not in settled_bets]
    if turn_id:
        mine = [r for r in out if r.get("turn_id") == turn_id]
        if mine:
            return mine
    return out


def way_stats(root: Path, slug: str, *, now: datetime | None = None) -> dict[str, int]:
    """Full denominator for section 7 (against superstition). ``expired`` is read, not written: uses with no outcome after USE_EXPIRES_AFTER."""
    rows = way_events(root, slug)
    cutoff = (now or datetime.now(timezone.utc)) - USE_EXPIRES_AFTER
    expired = sum(str(r.get("at") or "") < cutoff.strftime("%Y-%m-%dT%H:%M:%SZ") for r in open_uses_for_way(root, slug))
    closed_turns = {str(r.get("turn_id") or "") for r in rows if r.get("event") in OFFER_CLOSING_EVENTS}
    open_offers = len({str(r.get("turn_id") or "") for r in rows if r.get("event") == "offered"} - closed_turns)
    offered = unanswered = silent_in_review = could_not_answer = used = skipped = worked = did_not = cannot_tell = 0
    prompted_used = unprompted_used = code_settled = orion_settled = marked_events = 0
    after_skip_worked = after_skip_did_not = 0
    for r in rows:
        ev = r.get("event")
        if r.get("marked_turn"):
            marked_events += 1
        if ev == "offered":
            offered += 1
        elif ev == "unanswered":
            unanswered += 1
        elif ev == "silent_in_review":
            silent_in_review += 1
        elif ev == "could_not_answer":
            could_not_answer += 1
        elif ev == "used":
            used += 1
            if r.get("prompted"):
                prompted_used += 1
            else:
                unprompted_used += 1
        elif ev == "skipped":
            skipped += 1
        elif ev == "went":
            outcome = r.get("outcome")
            if r.get("after_skip"):
                if outcome == "worked":
                    after_skip_worked += 1
                elif outcome in ("did-not", "did_not"):
                    after_skip_did_not += 1
            else:
                if outcome == "worked":
                    worked += 1
                elif outcome in ("did-not", "did_not"):
                    did_not += 1
                elif outcome in ("cannot-tell", "cannot_tell"):
                    cannot_tell += 1
            if r.get("settled_by") == "code":
                code_settled += 1
            else:
                orion_settled += 1
    return {
        "offered": offered,
        "used": used,
        "skipped": skipped,
        "unanswered": unanswered,
        "silent_in_review": silent_in_review,
        "open_offers": open_offers,
        "could_not_answer": could_not_answer,
        "worked": worked,
        "did_not": did_not,
        "cannot_tell": cannot_tell,
        "expired": expired,
        "prompted_used": prompted_used,
        "unprompted_used": unprompted_used,
        "code_settled": code_settled,
        "orion_settled": orion_settled,
        "from_marked_turns": marked_events,
        "after_skip_worked": after_skip_worked,
        "after_skip_did_not": after_skip_did_not,
    }


def finalize_turn_offers(root: Path, *, turn_id: str, completed: bool) -> list[dict[str, Any]]:
    """At turn end, close each way offered in this turn that was neither used nor skipped: ``unanswered`` when the turn
    finished, ``could_not_answer`` when it did not. Only ``unanswered`` feeds the 14-day silence rule, so an offer whose
    process was killed counts as nothing. A review turn that finished writes ``silent_in_review``, which rests nothing:
    silence there is no answer (Juniper's yes of 2026-12-30, issue #6048)."""
    tid = (turn_id or "").strip()
    if not tid:
        return []
    rows = way_events(root)
    offered_rows = [r for r in rows if r.get("event") == "offered" and str(r.get("turn_id") or "") == tid]
    if not offered_rows:
        return []
    answered = {
        str(r.get("slug") or "")
        for r in rows
        if r.get("event") in OFFER_CLOSING_EVENTS and str(r.get("turn_id") or "") == tid
    }
    written: list[dict[str, Any]] = []
    for o in offered_rows:
        slug = str(o.get("slug") or "")
        if not slug or slug in answered:
            continue
        answered.add(slug)
        closing = "could_not_answer" if not completed else "silent_in_review" if o.get("review") else "unanswered"
        written.append(
            append_way_event(
                root,
                closing,
                slug,
                turn_id=tid,
                spot=o.get("spot"),
                by="code",
            )
        )
    return written


def extract_guard_texts(root: Path) -> list[tuple[str, str]]:
    """Free-text fields from .about.jsonl and .ways.jsonl for the mesh-edge personal-terms guard."""
    out: list[tuple[str, str]] = []
    for r in _read_jsonl(root / ".about.jsonl"):
        text = " ".join(str(r.get(k) or "") for k in ("slug", "ref") if r.get(k))
        if text.strip():
            out.append((".about.jsonl", text))
    for r in _read_jsonl(root / ".ways.jsonl"):
        text = " ".join(str(r.get(k) or "") for k in ("slug", "expect", "because", "ref", "spot") if r.get(k))
        if text.strip():
            out.append((".ways.jsonl", text))
    return out
