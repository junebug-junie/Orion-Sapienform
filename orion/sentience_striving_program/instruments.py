"""Load the instrument manifest and join it to live repo + database state.

This module is the *reducer* in the manifest's event->schema->reducer chain. It
owns no facts of its own: mechanical facts come from `orion/metrics/` (the
existing metric semantic layer) and from live Postgres; editorial facts come from
instruments.yaml. The join is the whole contribution.

Read-only throughout. Every database read goes through
`orion.metrics.liveness.open_readonly_connection`, the same connection helper the
metric layer's own liveness pass uses, so this cannot write to production.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


def _repo_root() -> Path:
    """The checkout this reducer reads repo facts from.

    `ORION_REPO_ROOT` first, following the same convention as
    `orion/memory_graph/project.py` and `orion/field/channel_glossary.py`.
    This is load-bearing, not defensive: the Hub image copies only `orion/` and
    `services/orion-hub/` into `/app` (verified live 2026-09-02 -- `/app/scripts`
    and `/app/services` do not exist inside `orion-athena-hub`), so a
    `__file__`-derived root made every instrument whose module lives under
    `scripts/` render MISSING and made every retention ceiling unresolvable --
    the single fact this board exists to surface. The full repo is already bind
    mounted at `/repo` with `ORION_REPO_ROOT=/repo` set in the Hub compose file.
    """
    override = str(os.environ.get("ORION_REPO_ROOT") or "").strip()
    if override and Path(override).is_dir():
        return Path(override)
    return Path(__file__).resolve().parents[2]


REPO_ROOT = _repo_root()
MANIFEST_PATH = Path(__file__).resolve().parent / "instruments.yaml"

# Claim kinds the manifest may declare. `sql` is checked against live Postgres;
# `absent_from_repo` is checked with ripgrep (it asserts a *deletion* held);
# `manual` records a human-run check that has no cheap automated form -- it is
# reported, never silently treated as passing.
CLAIM_KINDS = frozenset({"sql", "absent_from_repo", "manual"})

# Files whose own text is allowed to mention an `absent_from_repo` target: the
# manifest declares the string, and the program README narrates the retirement.
# Without this the gate would fire on its own declaration -- the same
# self-matching trap that has bitten detector work in this repo before.
_ABSENCE_SCAN_EXCLUDES = (
    "orion/sentience_striving_program/",
    "docs/",
    "CLAUDE.md",
    "AGENTS.md",
)


@dataclass(frozen=True)
class Claim:
    """One falsifiable statement the program currently rests on."""

    id: str
    question: str
    kind: str
    recorded: Any
    recorded_at: str
    sql: str | None = None
    target: str | None = None
    blocks: str | None = None
    note: str | None = None


@dataclass(frozen=True)
class Storage:
    """Where an instrument's output actually lands, and what bounds its history."""

    kind: str
    table: str | None = None
    ts_column: str | None = None
    graph: str | None = None
    graph_host_env: str | None = None
    retention_setting: str | None = None
    retention_service: str | None = None


@dataclass(frozen=True)
class Instrument:
    id: str
    title: str
    theory: str
    program_ref: str
    module: str
    outcome: str
    unlock: str
    last_reviewed: str
    storage: Storage
    claims: tuple[Claim, ...]
    entrypoint: str | None = None
    metrics: tuple[str, ...] = ()


@dataclass
class ClaimResult:
    """A claim re-run against live state."""

    claim: Claim
    observed: Any = None
    status: str = "UNKNOWN"  # HOLDS | DRIFTED | MANUAL | SKIPPED | ERROR
    detail: str = ""
    # Optional second SQL column: the raw value behind a boolean band verdict,
    # so a drift shows which bound broke (e.g. 3 vs 783), not just True -> False.
    context: Any = None

    @property
    def drifted(self) -> bool:
        return self.status == "DRIFTED"


@dataclass
class InstrumentState:
    """Everything the board renders for one instrument."""

    instrument: Instrument
    claims: list[ClaimResult] = field(default_factory=list)
    module_exists: bool = True
    entrypoint_exists: bool | None = None
    review_age_days: int | None = None
    review_stale: bool = False
    # Live storage shape -- None when the instrument has no table (kind: none,
    # graph) or when the database was not reachable.
    row_count: int | None = None
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    history_hours: float | None = None
    retention_hours: float | None = None
    retention_source: str = ""
    storage_note: str = ""
    consumers: list[str] = field(default_factory=list)
    consumer_note: str = ""


def _claim_from_raw(raw: dict[str, Any]) -> Claim:
    # A claim carrying `sql` is a sql claim; the manifest need not restate it.
    kind = raw.get("kind") or ("sql" if raw.get("sql") else "manual")
    if kind not in CLAIM_KINDS:
        raise ValueError(f"claim {raw.get('id')!r}: unknown kind {kind!r}")
    return Claim(
        id=raw["id"],
        question=raw["question"],
        kind=kind,
        recorded=raw.get("recorded"),
        recorded_at=str(raw.get("recorded_at", "")),
        sql=raw.get("sql"),
        target=raw.get("target"),
        blocks=raw.get("blocks"),
        note=raw.get("note"),
    )


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    """Parse instruments.yaml into outcomes + Instrument objects.

    Raises ValueError on a manifest that is internally inconsistent (an unknown
    outcome id, a duplicate instrument id, an unknown claim kind) -- these are
    authoring mistakes and should fail loudly rather than render as an empty
    panel.
    """
    raw = yaml.safe_load((path or MANIFEST_PATH).read_text())
    outcomes = raw["outcomes"]
    instruments: list[Instrument] = []
    seen: set[str] = set()
    for item in raw["instruments"]:
        if item["id"] in seen:
            raise ValueError(f"duplicate instrument id {item['id']!r}")
        seen.add(item["id"])
        if item["outcome"] not in outcomes:
            raise ValueError(
                f"instrument {item['id']!r} claims unknown outcome {item['outcome']!r}"
            )
        claims = tuple(_claim_from_raw(c) for c in item.get("claims") or ())
        for claim in claims:
            if claim.blocks and claim.blocks not in outcomes:
                raise ValueError(
                    f"claim {claim.id!r} blocks unknown outcome {claim.blocks!r}"
                )
        instruments.append(
            Instrument(
                id=item["id"],
                title=item["title"],
                theory=item["theory"],
                program_ref=item["program_ref"],
                module=item["module"],
                outcome=item["outcome"],
                unlock=item["unlock"].strip(),
                last_reviewed=str(item["last_reviewed"]),
                storage=Storage(**(item.get("storage") or {"kind": "none"})),
                claims=claims,
                entrypoint=item.get("entrypoint"),
                metrics=tuple(item.get("metrics") or ()),
            )
        )
    return {
        "version": raw["version"],
        "outcomes": outcomes,
        "review_max_age_days": int(raw.get("review_max_age_days", 90)),
        "instruments": instruments,
    }


def _parse_day(value: str) -> date | None:
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def check_repo_presence(inst: Instrument, root: Path | None = None) -> tuple[bool, bool | None]:
    """Does the module this instrument names still exist, with its entrypoint?

    This is the cheap half of the gate and the half that already caught two
    stale paths while the manifest was being written (`novelty_for_target` had
    moved to scoring.py; capability_policy.py lives under orion/autonomy/).
    """
    root = root or REPO_ROOT
    target = root / inst.module
    if not target.exists():
        return False, None
    if not inst.entrypoint:
        return True, None
    needle = f"def {inst.entrypoint}"
    if target.is_dir():
        # A package that declares an entrypoint still has to define it somewhere.
        # Returning True unchecked here let a manifest name a function that does
        # not exist and still pass `test_every_instrument_module_exists`.
        return True, any(
            needle in f.read_text(errors="ignore") for f in target.rglob("*.py")
        )
    return True, needle in target.read_text()


def _python_hit_paths_multi(patterns: list[str], root: Path) -> dict[str, list[str]]:
    """Pure-Python fallback for `_rg_hit_count` when ripgrep is unavailable.

    Uses os.walk with IN-PLACE pruning of `dirnames`, not `Path.rglob`. This is
    the whole point of the function's shape, so do not "simplify" it back:
    rglob yields every path recursively and only then lets a caller filter, so
    it still descends into everything. Measured live 2026-09-02 inside
    orion-athena-hub, where ripgrep is NOT installed and this path is the one
    that actually runs: /repo holds 434,401 files including a 293 MB .git and a
    640 MB graphify-out, and an rglob-based version took the board's page load
    to 78 SECONDS. Pruning skips those subtrees entirely.

    The host never showed it -- ripgrep exists there, and a linked worktree has
    no graphify-out and a .git FILE rather than a directory, so the fallback
    measured 1.0s against a tree missing exactly the two things that made the
    container slow.

    Takes ALL patterns in one walk rather than one walk per pattern: the manifest
    has more than one absence claim, and the traversal plus file read is the
    whole cost, so N patterns in one pass costs what one pattern used to.
    Searches bytes rather than decoded text for the same reason -- decoding every
    source file to find a fixed ASCII symbol name is pure overhead.
    """
    skip_dirs = {
        ".git", "node_modules", "__pycache__", ".venv", "venv", "graphify-out",
        ".mypy_cache", ".pytest_cache", ".ruff_cache", ".claude", ".worktrees",
    }
    # An absence claim asserts a code deletion held; binaries and media cannot
    # contain a Python symbol name and are the bulk of the bytes when a scan
    # does wander somewhere large.
    skip_suffixes = {
        ".pyc", ".pyo", ".so", ".bin", ".pack", ".idx", ".png", ".jpg", ".jpeg",
        ".gif", ".webp", ".mp3", ".mp4", ".wav", ".pdf", ".zip", ".gz", ".whl",
        ".ttf", ".woff", ".woff2", ".ico", ".onnx", ".pt", ".npy", ".sqlite3",
    }
    needles = {p: p.encode("utf-8", errors="ignore") for p in patterns}
    out: dict[str, list[str]] = {p: [] for p in patterns}
    for dirpath, dirnames, filenames in os.walk(root):
        # In-place mutation is what prunes the traversal; a filtered copy would
        # not, and os.walk documents this as the supported mechanism.
        dirnames[:] = [
            d for d in dirnames if d not in skip_dirs and not d.startswith(".")
        ]
        for name in filenames:
            if name.startswith(".") or Path(name).suffix.lower() in skip_suffixes:
                continue
            full = Path(dirpath) / name
            try:
                blob = full.read_bytes()
            except (OSError, ValueError):
                continue
            for pat, needle in needles.items():
                if needle in blob:
                    try:
                        out[pat].append(str(full.relative_to(root)))
                    except ValueError:
                        continue
    return out


def _python_hit_paths(pattern: str, root: Path) -> list[str]:
    """Single-pattern convenience wrapper over the batched walk."""
    return _python_hit_paths_multi([pattern], root)[pattern]


def _apply_excludes(paths: list[str]) -> int:
    """Count paths that are not in an excluded tree. 0 means the deletion held."""
    return len([
        line for line in paths
        if line.strip()
        # removeprefix, not lstrip: lstrip takes a CHARACTER SET, so `./.claude/x`
        # would strip the hidden directory's own leading dot and yield `claude/x`.
        and not any(
            line.strip().removeprefix("./").startswith(x)
            for x in _ABSENCE_SCAN_EXCLUDES
        )
    ])


def absence_counts(targets: list[str], root: Path) -> dict[str, int]:
    """Non-excluded hit count per target. 0 means that deletion still holds.

    Batched deliberately. Both backends cost one repo traversal, so resolving
    every absence claim together is what keeps this off the page-load critical
    path -- see `_python_hit_paths_multi` for the 78s incident that made the
    difference matter.
    """
    if not targets:
        return {}
    try:
        out: dict[str, int] = {}
        for target in targets:
            proc = subprocess.run(
                ["rg", "--files-with-matches", "--fixed-strings", target, "."],
                cwd=root, capture_output=True, text=True,
            )
            # rg exits 1 for "no matches" -- the passing case, not an error.
            if proc.returncode not in (0, 1):
                raise RuntimeError(f"rg failed for {target!r}: {proc.stderr.strip()}")
            out[target] = _apply_excludes(proc.stdout.splitlines())
        return out
    except FileNotFoundError:
        # No ripgrep (the Hub container is like this). One walk, all targets.
        found = _python_hit_paths_multi(targets, root)
        return {t: _apply_excludes(found[t]) for t in targets}


def _rg_hit_count(pattern: str, root: Path) -> int:
    """Single-target convenience wrapper. Prefer `absence_counts` for many."""
    return absence_counts([pattern], root)[pattern]


def evaluate_claim(
    claim: Claim,
    conn: Any | None,
    root: Path | None = None,
    static_only: bool = False,
    precomputed_absence: dict[str, int] | None = None,
) -> ClaimResult:
    """Re-run one claim against live state and compare to its recorded value.

    `static_only` is for CI, which has no database. SQL claims then report
    SKIPPED -- deliberately a third state, not HOLDS and not ERROR. Reporting
    them HOLDS would let a gate nobody can run read as green, and ERROR would
    make the static lane permanently red and get it switched off. The repo's
    static-gate workflow admits DB-free gates only, so without this the gate
    could not join CI at all -- and a gate nothing runs is the decoration this
    whole manifest argues against.
    """
    root = root or REPO_ROOT
    result = ClaimResult(claim=claim)

    if static_only and claim.kind == "sql":
        result.status = "SKIPPED"
        result.detail = "needs a database; not checked in the static lane"
        return result

    if claim.kind == "manual":
        result.status = "MANUAL"
        result.observed = claim.recorded
        result.detail = "human-run check; reported as recorded, never auto-passed"
        return result

    try:
        if claim.kind == "absent_from_repo":
            target = claim.target or ""
            if precomputed_absence is not None and target in precomputed_absence:
                result.observed = precomputed_absence[target]
            else:
                result.observed = _rg_hit_count(target, root)
        else:
            if conn is None:
                result.status = "ERROR"
                result.detail = "no database connection"
                return result
            with conn.cursor() as cur:
                cur.execute(claim.sql)
                row = cur.fetchone()
            result.observed = row[0] if row else None
            if row is not None and len(row) > 1:
                result.context = row[1]
    except Exception as exc:  # noqa: BLE001 -- a broken claim must not kill the board
        result.status = "ERROR"
        result.detail = str(exc)
        return result

    recorded = claim.recorded
    # Compare numerically when both sides are numbers, so a YAML int and a
    # Postgres bigint do not read as drift.
    try:
        same = float(recorded) == float(result.observed)
    except (TypeError, ValueError):
        same = recorded == result.observed
    result.status = "HOLDS" if same else "DRIFTED"
    if not same:
        result.detail = f"recorded {recorded!r} on {claim.recorded_at}, live reads {result.observed!r}"
    if result.context is not None:
        sep = "; " if result.detail else ""
        result.detail = f"{result.detail}{sep}value behind it: {result.context!r}"
    return result


def _storage_state(inst: Instrument, conn: Any, state: InstrumentState) -> None:
    """Fill in row count, history span, and the retention ceiling bounding it."""
    st = inst.storage
    if st.kind in ("none", "graph") or not st.table:
        state.storage_note = f"no SQL table (kind: {st.kind})"
        return
    ts = st.ts_column or "created_at"
    # Deliberately COUNT(*), not pg_stat_user_tables.n_live_tup: on 2026-09-02
    # n_live_tup read 0 for substrate_attention_self_model while the real count
    # was 19,774. A stats-view read would have rendered a live instrument as dead.
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*), min({ts}), max({ts}) FROM {st.table}")  # noqa: S608
        count, first, last = cur.fetchone()
    state.row_count = count
    state.first_seen = first
    state.last_seen = last
    if first and last:
        state.history_hours = (last - first).total_seconds() / 3600.0
    if st.kind == "singleton":
        state.storage_note = (
            "singleton upsert -- current value only, no history is recoverable "
            "from this table by construction"
        )
    elif st.kind == "derived":
        # A shared table this instrument READS. Without this note the board
        # renders a busy upstream table's freshness as the instrument's own
        # output: the emergent-clustering probe is run by hand (twice, ever) yet
        # substrate_attention_frames is written every tick, so "writing now, 1m
        # ago" would be a false liveness reading -- exactly the failure the board
        # exists to catch.
        state.storage_note = (
            f"{st.table} is this instrument's INPUT, not its output -- the row "
            "count and last-write above describe that shared table, not this "
            "instrument's own activity"
        )


def resolve_retention_hours(
    inst: Instrument, root: Path | None = None
) -> tuple[float | None, str]:
    """Read the retention ceiling bounding this instrument's recoverable history.

    Returns (hours, source). Prefers the service `.env` -- the value actually in
    force -- and falls back to `.env_example`.

    The fallback is load-bearing, not defensive: `.env` is gitignored, so it does
    not exist in a fresh worktree or in CI. Without it this returned None there
    and the board silently rendered no ceiling at all, which is the exact failure
    it was built to expose. `source` is reported so a reader can tell a live
    value from a template default rather than having to trust the number.
    """
    root = root or REPO_ROOT
    st = inst.storage
    if not st.retention_setting or not st.retention_service:
        return None, ""
    base = root / "services" / st.retention_service
    problem = ""
    for name in (".env", ".env_example"):
        env_path = base / name
        if not env_path.exists():
            continue
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{st.retention_setting}="):
                try:
                    return float(line.split("=", 1)[1].strip()), name
                except ValueError:
                    # Keep looking. Returning here meant one unparseable live
                    # value (`...=168  # 7 days`) suppressed the ceiling entirely
                    # rather than falling back to the template default.
                    problem = problem or f"{name} (unparseable)"
                break
    return None, problem or "not found"


def scan_metrics(instruments: Iterable[Instrument]) -> tuple[Any, Any]:
    """(metric graph, one repo scan for every metric these instruments name)."""
    from orion.metrics.consumers import scan_repo
    from orion.metrics.lineage import build_graph

    graph = build_graph()
    urns = {urn for inst in instruments for urn in inst.metrics}
    return graph, scan_repo({graph.nodes[urn].scan_token for urn in urns if urn in graph.nodes})


def resolve_consumers(inst: Instrument, scanned: tuple[Any, Any] | None = None) -> tuple[list[str], str]:
    """Blast radius for this instrument's metrics, from the metric semantic layer.

    Reuses orion.metrics rather than rescanning. `ScanResult.consumers_for()`
    excludes tests and low-confidence access kinds on its own; the
    registry-of-origin exclusion is the CALLER's job and is passed explicitly
    below, exactly as `check_metric_lineage.py --metric` does -- so the board and
    that CLI cannot disagree about who consumes what.

    Returns (consumers, note). The note carries the reason whenever the list is
    empty, so an unreachable or failed scan is never rendered as the much
    stronger claim "nothing consumes this."

    `scanned` is scan_metrics() over a list that includes this instrument. Without it, this scans the repo itself.
    """
    if not inst.metrics:
        return [], "instrument declares no metric URNs"
    try:
        graph, scan = scanned or scan_metrics([inst])
        tokens = {
            node.scan_token
            for urn in inst.metrics
            for node in [graph.nodes.get(urn)]
            if node is not None
        }
        unknown = [u for u in inst.metrics if u not in graph.nodes]
        if unknown:
            # A URN the metric layer cannot resolve is an authoring error in the
            # manifest, not an empty result -- say so rather than report zero.
            return [], f"unresolved metric URN(s): {', '.join(unknown)}"
    except Exception as exc:  # noqa: BLE001
        return [], f"metric layer scan failed: {exc}"

    out: list[str] = []
    for token in sorted(tokens):
        # exclude_paths is required, not optional: consumers_for()'s own docstring
        # records that omitting the registry-of-origin inverted the metric tool's
        # central claim (38 of 57 organ tokens whose ONLY high-confidence non-test
        # hit was the registry declaring them). Every other caller in the repo
        # passes it; this one must too or the board and check_metric_lineage.py
        # disagree about blast radius.
        for hit in scan.consumers_for(
            token, exclude_paths=graph.registry_sources_for(token)
        ):
            loc = f"{hit.path}:{hit.line}"
            if loc not in out:
                out.append(loc)
    return out, "" if out else "metric layer resolved no non-test consumers"


def build_state(
    manifest: dict[str, Any] | None = None,
    conn: Any | None = None,
    root: Path | None = None,
    with_consumers: bool = True,
    static_only: bool = False,
) -> list[InstrumentState]:
    """Join manifest + repo + live database into what the board renders."""
    manifest = manifest or load_manifest()
    root = root or REPO_ROOT
    max_age = manifest["review_max_age_days"]
    today = datetime.now(timezone.utc).date()

    # One traversal for every absence claim in the manifest, rather than one
    # per claim inside the loop below.
    absence_targets = [
        c.target
        for inst in manifest["instruments"]
        for c in inst.claims
        if c.kind == "absent_from_repo" and c.target
    ]
    try:
        precomputed_absence = absence_counts(sorted(set(absence_targets)), root)
    except Exception:  # noqa: BLE001 -- fall back to per-claim resolution
        precomputed_absence = None

    scanned = None
    if with_consumers:
        try:
            scanned = scan_metrics(manifest["instruments"])
        except Exception:  # noqa: BLE001 -- resolve_consumers tries again and records why
            pass

    states: list[InstrumentState] = []
    for inst in manifest["instruments"]:
        state = InstrumentState(instrument=inst)
        state.module_exists, state.entrypoint_exists = check_repo_presence(inst, root)

        reviewed = _parse_day(inst.last_reviewed)
        if reviewed:
            state.review_age_days = (today - reviewed).days
            state.review_stale = state.review_age_days > max_age

        state.retention_hours, state.retention_source = resolve_retention_hours(
            inst, root
        )

        if conn is not None:
            try:
                _storage_state(inst, conn, state)
            except Exception as exc:  # noqa: BLE001
                state.storage_note = f"storage read failed: {exc}"

        state.claims = [
            evaluate_claim(
                c, conn, root, static_only=static_only,
                precomputed_absence=precomputed_absence,
            )
            for c in inst.claims
        ]

        if with_consumers:
            state.consumers, state.consumer_note = resolve_consumers(inst, scanned)

        states.append(state)
    return states
