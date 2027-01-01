#!/usr/bin/env python3
"""The integration gate: every new producer of Orion experience is registered, or exempt with a reason.

Spec: docs/superpowers/specs/2026-11-15-orion-integration-and-a-life-design.md, Part A.6. CLAUDE.md
section "Integration gate" is the rule; this is its check. The registry is
``config/integration/organs.yaml``. Structural only: YAML, AST and git, no live data.

What it detects (the spec's list, nothing more):

1. every family in ``config/physiology/families.yaml`` belongs to exactly one organ, or is in
   ``exempt_families`` with a reason;
2. every ``DurableWorkflowV1`` value (``orion/schemas/durable_run.py``) belongs to exactly one organ, or is in
   ``exempt_workflows`` with a reason;
3. every module in ``orion/prime/intention_sources/`` is listed under one organ's ``intention_sources`` (the
   organ is not required to emit yet: today's only adapter belongs to ``intention``, exempt from emitting);
4. every ``TemporalSourceKind`` value belongs to exactly one organ, and every organ with no
   ``temporal_sources`` has an ``exempt_emit`` reason;
5. every organ either names a ``reads_now`` module that exists, READS the now (imports
   ``orion.temporal_self.now`` or uses the ``/temporal-self/now`` route in code) and RECORDS cites (references
   ``record_use`` or the ``/temporal-self/now/use`` route in code), or has an ``exempt_read`` reason. Docstrings
   and comments never count (AST, ``ast.Expr`` strings skipped). An organ may not hold both a claim and its
   exemption (``temporal_sources`` + ``exempt_emit``, ``reads_now`` + ``exempt_read``);
6. every channel ADDED to ``orion/bus/channels.yaml`` since the merge base with ``origin/main`` is named by
   one organ's ``channels`` or by ``exempt_channels`` with a reason (existing channels are not re-litigated);
7. every organ has exactly one of ``acts`` (the ``grammar_acts`` actors it files its own acts under), ``exempt_acts``
   (it will never act) or ``owed_acts`` (it should, and does not yet), the last two with a reason. ``owed_acts`` may stand beside
   ``acts`` for an organ that files some of its acts and owes the rest. Every actor the
   code builds an act for (AST scan, ``orion/integration/act_actors.py``) is claimed by exactly one organ, every
   claimed actor is built somewhere, and a call whose actor cannot be read from the source fails unless
   ``PASS_THROUGH`` there names it. ``owed_acts`` only shrinks: an organ that did not owe acts at the merge base
   cannot start to. ``unproven_acts`` (an actor with no live row yet) names a claimed actor, a date and a why;
   ``retired_acts`` (an organ's old actor: rows, but no code) names a date and a why. The live half in
   ``scripts/check_substrate_ladder_liveness.py`` reads both.
8. every organ is in exactly one part of the mind in ``config/mind_view/mind_map.yaml``, or in its ``exempt_parts`` with a
   reason, every service that channels.yaml lets publish has a place on that map, and everything that map names exists (``orion/integration/mind_map.py`` ``check_map``). The Mind view in Hub is
   drawn from that file, so an organ that is not placed would be missing from the picture.
9. every organ in ``config/integration/organs.yaml`` has a valid ``#rrggbb`` color in ``ORGAN_COLORS``
   (``services/orion-hub/static/js/inner-sky-core.js``, shared by Inner Sky and Mind view), with no stale organ keys
   left behind (other than ``unregistered``).
10. every active ``TemporalSourceKind`` (excluding ``mind_map.yaml`` ``retired_kinds``) is classified once under
    ``chronology:`` in ``config/integration/organs.yaml`` (``arcs``, ``folded``, or ``experience_only`` with a valid
    category and reason), keeping ``chronology.experience_only`` in lockstep with
    ``orion.temporal_self.sources.EXPERIENCE_ONLY_KINDS`` and ``chronology.arcs`` values within ``ArcKind``.
11. every service named in Body Atlas's declared host files (``mesh-utilities/common/include_services_*.txt``,
    ``config/biometrics/node_catalog.yaml`` ``runs_services``) maps to a folder under ``services/`` or a compose
    service in ``services/*/docker-compose*.yml``, and every service declaring tables, ``shared_writers``, or ``reads``
    in ``config/integration/postgres_table_writers.yaml`` maps to a real folder under ``services/``.

Also: a registry entry naming a producer (family, workflow, adapter, kind, channel) that does not exist fails.

Not seen (stated plainly): a producer that writes a new table with no family, workflow, adapter or channel
(``scripts/report_integration_coverage.py`` shows its kind as unregistered once it lands in
``temporal_self_event``), and a new Prime concern source (CLAUDE.md names it, but concern sources are
``_read_*`` methods in services/orion-mind/app/prime_loop.py, not modules a check can enumerate). Rule 7 checks that an organ
acts under its own name, not that it names what caused the act (issue #5590).

Run from the repo root:

    python3 scripts/check_integration_seam.py
    python3 scripts/check_integration_seam.py --base origin/main   # the ref new channels are diffed against
    python3 scripts/check_integration_seam.py --require-base       # CI: no merge base is a failure, not a skip
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orion.integration import mind_map  # noqa: E402
from orion.integration.act_actors import PASS_THROUGH, ActScan, scan  # noqa: E402
from orion.mind_atlas.normalize import normalize_node  # noqa: E402

REGISTRY = "config/integration/organs.yaml"
FAMILIES = "config/physiology/families.yaml"
CHANNELS = "orion/bus/channels.yaml"
INTENTION_SOURCES = "orion/prime/intention_sources"
INNER_SKY_CORE = "services/orion-hub/static/js/inner-sky-core.js"
TEMPORAL_SELF_SOURCES = "services/orion-durable-runs/app/temporal_self_sources.py"
NODE_CATALOG = "config/biometrics/node_catalog.yaml"
INCLUDE_SERVICES_GLOB = "mesh-utilities/common/include_services_*.txt"
NOW_MODULE = "orion.temporal_self.now"
NOW_ROUTE = "/temporal-self/now"
USE_ROUTE = "/temporal-self/now/use"
ACT_KEYS = ("acts", "exempt_acts", "owed_acts")
FOLDED_ROLES = frozenset({"context", "constraint", "expectation"})
EXPERIENCE_ONLY_CATEGORIES = frozenset({"standing_state", "point_receipt", "high_frequency", "telemetry", "deferred_arc"})
FALLBACK_GREY_COLORS = frozenset({"#888888", "#9aa3c7"})
MIN_PAIRWISE_DELTA_E = 16.0  # baseline floor across existing registered organs (painting <-> personality = 16.1)
MIN_PURSUIT_DELTA_E = 40.0   # pursuit must stand clearly apart from every other organ (inner-sky-core.test.js)
MAX_DEFERRED_DAYS_WITHOUT_ISSUE = 90  # total age (until - since) before a tracked GitHub issue: N is mandatory
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SOURCE_QUERY_RE = re.compile(r"""SourceQuery\(\s*['"]([a-zA-Z0-9_]+)['"]""")
_QUOTED_COUNT_RE = re.compile(r"(?:~\s*\d|\b\d+\s*(?:rows?|/day|per\s+day)\b)", re.I)
FIX = f"Fix: register it under an organ in {REGISTRY}, or add an exemption with a reason there."


class _ComposeYamlLoader(yaml.SafeLoader):
    """SafeLoader that accepts Docker Compose tags like ``!override`` and ``!reset``."""


_ComposeYamlLoader.add_multi_constructor("!", lambda _loader, _suffix, _node: None)


@dataclass
class Inputs:
    """Everything the check reads, gathered once, so tests can plant any mutation."""

    registry: Mapping[str, Any]
    families: list[str]
    workflows: list[str]
    intention_sources: list[str]
    temporal_kinds: list[str]
    channels_now: list[str]
    channels_base: Optional[list[str]]  # None: no merge base (the channel rule reports it cannot run)
    act_scan: ActScan  # the actors the code builds acts for
    repo_root: Path = REPO_ROOT
    base_ref: str = "origin/main"
    base_registry: Optional[Mapping[str, Any]] = None  # for listing NEW exemptions (reviewer read)
    notes: list[str] = field(default_factory=list)
    producers: Mapping[str, Any] = field(default_factory=dict)  # service -> channels it publishes on, from channels.yaml
    mind: Optional[Mapping[str, Any]] = None  # config/mind_view/mind_map.yaml; gather() always reads it, None skips rule 8
    base_mind: Optional[Mapping[str, Any]] = None  # {} when the merge base has no map: then every exemption is new
    writers: Mapping[str, Any] = field(default_factory=dict)
    services: list[str] = field(default_factory=list)  # folders under services/
    # Optional pre-gathered inputs for Rules 9-11 (None skips each rule, mirroring mind=None in planted unit tests).
    organ_colors: Optional[Mapping[str, str]] = None
    arc_kinds: Optional[list[str]] = None
    arc_source_kinds: Optional[Mapping[str, str]] = None
    folded_source_kinds: Optional[Mapping[str, str]] = None
    experience_only_kinds: Optional[list[str]] = None
    retired_kinds: Optional[list[str]] = None
    code_retired_kinds: Optional[list[str]] = None
    source_query_kinds: Optional[list[str]] = None
    body_atlas_declared: Optional[Mapping[str, Any]] = None
    today: date = field(default_factory=date.today)


# --------------------------------------------------------------------------- gather (I/O)


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def _channel_names(doc: Any) -> list[str]:
    chans = (doc or {}).get("channels") or []
    return [str(c["name"]) for c in chans if isinstance(c, dict) and c.get("name")]


def _producers(doc: Any) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for ch in (doc or {}).get("channels") or []:
        for service in ch.get("producer_services") or []:
            if service != "*":
                out.setdefault(str(service), []).append(str(ch["name"]))
    return out


def parse_organ_colors(text: str) -> dict[str, str]:
    """Parse ``var ORGAN_COLORS = { ... }`` from ``services/orion-hub/static/js/inner-sky-core.js``."""
    stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    stripped = re.sub(r"//[^\n]*", "", stripped)
    m = re.search(r"var\s+ORGAN_COLORS\s*=\s*\{([^}]*)\}", stripped, flags=re.S)
    if not m:
        return {}
    out: dict[str, str] = {}
    for qkey, bkey, val in re.findall(r"""(?:['"]([a-zA-Z0-9_-]+)['"]|([a-zA-Z_][a-zA-Z0-9_-]*))\s*:\s*['"]([^'"]*)['"]""", m.group(1)):
        out[qkey or bkey] = val
    return out


def _hex_to_lab(hex_color: str) -> tuple[float, float, float]:
    """CIE Lab (D65) matching the perceptual distance test in inner-sky-core.test.js."""
    rgb = [int(hex_color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089
    fx, fy, fz = (t ** (1.0 / 3.0) if t > 0.008856 else 7.787 * t + 16.0 / 116.0 for t in (x, y, z))
    return (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))


def _delta_e(c1: str, c2: str) -> float:
    a, b = _hex_to_lab(c1), _hex_to_lab(c2)
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _source_query_kinds(root: Path) -> list[str]:
    path = root / TEMPORAL_SELF_SOURCES
    if not path.is_file():
        return []
    return sorted(set(_SOURCE_QUERY_RE.findall(path.read_text(encoding="utf-8"))))


def _compose_services(root: Path) -> list[str]:
    found: set[str] = set()
    for path in sorted((root / "services").glob("*/docker-compose*.yml")):
        try:
            doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeYamlLoader) or {}
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(doc, Mapping) and isinstance(doc.get("services"), Mapping):
            found.update(str(k) for k in doc["services"])
    return sorted(found)


def _body_atlas_declared(root: Path, writers: Mapping[str, Any]) -> dict[str, Any]:
    host_services: list[tuple[str, str]] = []
    for path in sorted(root.glob(INCLUDE_SERVICES_GLOB)):
        rel = path.relative_to(root).as_posix()
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                host_services.append((rel, line))
    cat_path = root / NODE_CATALOG
    if cat_path.is_file():
        cat = yaml.safe_load(cat_path.read_text(encoding="utf-8")) or {}
        for section in ("nodes", "unmonitored_nodes"):
            for node, spec in (cat.get(section) or {}).items():
                for svc in (spec or {}).get("runs_services") or []:
                    host_services.append((f"{NODE_CATALOG}:{section}.{node}", str(svc)))
    writer_services: list[tuple[str, str]] = []
    for svc, spec in (writers.get("services") or {}).items():
        spec = spec or {}
        writer_services.append((f"{mind_map.WRITERS}:services.{svc}", str(svc)))
        for entry in spec.get("tables") or []:
            if not isinstance(entry, Mapping):
                continue
            for sw in entry.get("shared_writers") or []:
                if isinstance(sw, Mapping) and sw.get("service"):
                    writer_services.append((f"{mind_map.WRITERS}:{entry.get('name')}.shared_writers", str(sw["service"])))
    return {
        "compose_services": _compose_services(root),
        "host_services": host_services,
        "writer_services": writer_services,
    }


def gather(root: Path = REPO_ROOT, base_ref: str = "origin/main") -> Inputs:
    from typing import get_args

    from orion.schemas.durable_run import DurableWorkflowV1
    from orion.schemas.temporal_self import ArcKind, TemporalSourceKind
    from orion.temporal_self.arcs import ARC_SOURCE_KINDS, FOLDED_SOURCE_KINDS
    from orion.temporal_self.sources import EXPERIENCE_ONLY_KINDS, RETIRED_KINDS

    registry = yaml.safe_load((root / REGISTRY).read_text(encoding="utf-8")) or {}
    families = sorted(((yaml.safe_load((root / FAMILIES).read_text(encoding="utf-8")) or {}).get("families") or {}))
    sources = sorted(p.stem for p in (root / INTENTION_SOURCES).glob("*.py") if p.stem != "__init__")
    channel_doc = yaml.safe_load((root / CHANNELS).read_text(encoding="utf-8"))
    channels_now = _channel_names(channel_doc)
    mind_doc = yaml.safe_load((root / mind_map.MAP).read_text(encoding="utf-8")) or {}
    writers_doc = yaml.safe_load((root / mind_map.WRITERS).read_text(encoding="utf-8")) or {}
    sky_core_path = root / INNER_SKY_CORE
    organ_colors = parse_organ_colors(sky_core_path.read_text(encoding="utf-8")) if sky_core_path.is_file() else {}
    notes: list[str] = []
    channels_base: Optional[list[str]] = None
    base_registry: Optional[Mapping[str, Any]] = None
    base_mind: Optional[Mapping[str, Any]] = None
    merge_base = (_git(root, "merge-base", "HEAD", base_ref) or "").strip()
    if merge_base:
        old = _git(root, "show", f"{merge_base}:{CHANNELS}")
        channels_base = _channel_names(yaml.safe_load(old)) if old is not None else []
        old_reg = _git(root, "show", f"{merge_base}:{REGISTRY}")
        base_registry = yaml.safe_load(old_reg) if old_reg else {}
        old_mind = _git(root, "show", f"{merge_base}:{mind_map.MAP}")
        base_mind = yaml.safe_load(old_mind) if old_mind else {}
    else:
        notes.append(f"no merge base with {base_ref}: the new-channel rule (6) and the owed_acts limit (7) did not run")
    return Inputs(registry=registry, families=families, workflows=sorted(get_args(DurableWorkflowV1)),
                  intention_sources=sources, temporal_kinds=sorted(get_args(TemporalSourceKind)),
                  channels_now=channels_now, channels_base=channels_base, act_scan=scan(root), repo_root=root, base_ref=base_ref,
                  base_registry=base_registry, notes=notes, base_mind=base_mind, producers=_producers(channel_doc),
                  mind=mind_doc, writers=writers_doc,
                  services=sorted(p.name for p in (root / "services").iterdir() if p.is_dir()),
                  organ_colors=organ_colors,
                  arc_kinds=sorted(get_args(ArcKind)),
                  arc_source_kinds=dict(ARC_SOURCE_KINDS),
                  folded_source_kinds=dict(FOLDED_SOURCE_KINDS),
                  experience_only_kinds=sorted(EXPERIENCE_ONLY_KINDS),
                  retired_kinds=sorted((mind_doc.get("retired_kinds") or {}).keys()),
                  code_retired_kinds=sorted(RETIRED_KINDS),
                  source_query_kinds=_source_query_kinds(root),
                  body_atlas_declared=_body_atlas_declared(root, writers_doc))


# --------------------------------------------------------------------------- check (pure but for rule 5's file reads)


def _reason(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _owners(organs: Mapping[str, Any], key: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, spec in organs.items():
        for item in (spec or {}).get(key) or []:
            out.setdefault(str(item), []).append(str(name))
    return out


def _code_strings(tree: ast.AST) -> list[str]:
    """String constants used as values in code: docstrings and other bare-expression strings are skipped."""
    skip = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip]


def _reads_the_now(path: Path) -> tuple[bool, bool]:
    """(reads, records): reads = imports orion.temporal_self.now or uses the /temporal-self/now route in code;
    records = references ``record_use`` or uses the /temporal-self/now/use route in code."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False, False
    reads = records = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == NOW_MODULE or a.name.startswith(NOW_MODULE + ".")
                                                for a in node.names):
            reads = True
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == NOW_MODULE or (mod == "orion.temporal_self" and any(a.name == "now" for a in node.names)):
                reads = True
                records = records or any(a.name == "record_use" for a in node.names)
        elif isinstance(node, ast.Name) and node.id == "record_use":
            records = True
        elif isinstance(node, ast.Attribute) and node.attr == "record_use":
            records = True
    for text in _code_strings(tree):
        if USE_ROUTE in text:
            records = True
        if NOW_ROUTE in text.replace(USE_ROUTE, ""):
            reads = True
    return reads, records


def _covered(kind: str, items: Iterable[str], owners: Mapping[str, list[str]], exempt: Mapping[str, Any],
             where: str) -> list[str]:
    errs = []
    for item in items:
        own = owners.get(item, [])
        if len(own) > 1:
            errs.append(f"{kind} {item!r} is claimed by {len(own)} organs ({', '.join(own)}) in {REGISTRY}; one organ each.")
        elif not own and not _reason(exempt.get(item)):
            errs.append(f"{kind} {item!r} ({where}) belongs to no organ and has no exemption. {FIX}")
        elif own and item in exempt:
            errs.append(f"{kind} {item!r} is both claimed by {own[0]} and exempt in {REGISTRY}; pick one.")
    return errs


def _unknown(kind: str, owners: Mapping[str, list[str]], exempt: Mapping[str, Any], real: Iterable[str]) -> list[str]:
    real_set = set(real)
    stale = sorted((set(owners) | set(exempt)) - real_set)
    return [f"{kind} {s!r} is named in {REGISTRY} but does not exist; remove it." for s in stale]


def _check_acts(inp: Inputs, organs: Mapping[str, Any]) -> list[str]:
    """Rule 7: each organ acts under its own name, says why it never will, or owes it."""
    errs: list[str] = []
    for name, spec in organs.items():
        spec = spec or {}
        have = [k for k in ACT_KEYS if k in spec]
        # An organ that files some of its acts and owes the rest says both, so paying a part does not hide what is left.
        if have == ["acts", "owed_acts"] and not _reason(spec["owed_acts"]):
            errs.append(f"organ {name!r}: owed_acts in {REGISTRY} has no reason; it always says why.")
            continue
        if len(have) != 1 and have != ["acts", "owed_acts"]:
            errs.append(f"organ {name!r} has {' and '.join(have) or 'none of ' + ', '.join(ACT_KEYS)} in {REGISTRY}; it "
                        f"needs exactly one (owed_acts may stand beside acts): acts (the actors it files grammar_acts under), exempt_acts (why it never "
                        f"acts) or owed_acts (what it does that is not an act yet).")
        elif have[0] != "acts":
            if not _reason(spec[have[0]]):
                errs.append(f"organ {name!r}: {have[0]} in {REGISTRY} has no reason; it always says why.")
        elif not (isinstance(spec["acts"], list) and spec["acts"] and all(_reason(a) for a in spec["acts"])):
            errs.append(f"organ {name!r}: acts in {REGISTRY} must be a list of at least one actor name.")
    if errs:
        return errs  # the ownership checks below read these fields
    # The ratchet. A base registry from before rule 7 has none of the fields: nothing to compare.
    base = (inp.base_registry or {}).get("organs") or {}
    if any(k in (spec or {}) for spec in base.values() for k in ACT_KEYS):
        for name, spec in organs.items():
            if "owed_acts" in (spec or {}) and "owed_acts" not in (base.get(name) or {}):
                errs.append(f"organ {name!r} owes acts now and did not at the merge base with {inp.base_ref}: owed_acts "
                            f"only shrinks. Build its act (orion/grammar/acts.py build_act) in this change, or write "
                            f"exempt_acts if it will never choose to do anything.")
    owners = _owners(organs, "acts")
    for actor, sites in sorted(inp.act_scan.actors.items()):
        own = owners.get(actor, [])
        if len(own) > 1:
            errs.append(f"act actor {actor!r} is claimed by {len(own)} organs ({', '.join(own)}) in {REGISTRY}; one organ each.")
        elif not own:
            errs.append(f"act actor {actor!r} (built at {', '.join(sites)}) belongs to no organ. Fix: add it to its "
                        f"organ's acts in {REGISTRY}.")
    for actor in sorted(set(owners) - set(inp.act_scan.actors)):
        errs.append(f"act actor {actor!r} is claimed by {owners[actor][0]} in {REGISTRY} but no code builds an act for it; "
                    f"remove it, or build the act. If it has rows already, move it to that organ's retired_acts.")
    for expr, where in inp.act_scan.unresolved:
        if expr not in PASS_THROUGH:
            errs.append(f"{where}: cannot read which actor this act is filed under ({expr.split('::', 1)[1]}). Pass a "
                        f"literal or a module constant, or add {expr!r} to PASS_THROUGH in orion/integration/act_actors.py "
                        f"with a reason.")
    for expr in sorted(set(PASS_THROUGH) - {e for e, _ in inp.act_scan.unresolved}):
        errs.append(f"PASS_THROUGH in orion/integration/act_actors.py names {expr!r}, which no call uses; remove it.")
    for actor, entry in ((inp.registry or {}).get("unproven_acts") or {}).items():
        entry = entry if isinstance(entry, Mapping) else {}
        if actor not in owners:
            errs.append(f"unproven_acts.{actor} in {REGISTRY}: no organ claims this actor; remove the entry.")
        if type(entry.get("until")) is not date or not _reason(entry.get("why")):
            errs.append(f"unproven_acts.{actor} in {REGISTRY} needs until: YYYY-MM-DD (unquoted) and a why.")
    retired = _owners(organs, "retired_acts")
    for actor, own in retired.items():
        if len(own) > 1 or actor in owners or actor in inp.act_scan.actors:
            errs.append(f"retired act actor {actor!r} ({', '.join(own)}) in {REGISTRY} is retired twice, still claimed, or "
                        f"still built by code.")
        entry = organs[own[0]]["retired_acts"][actor]
        entry = entry if isinstance(entry, Mapping) else {}
        if type(entry.get("last")) is not date or not _reason(entry.get("why")):
            errs.append(f"retired act actor {actor!r} ({own[0]}) in {REGISTRY} needs last: YYYY-MM-DD (unquoted, the last day "
                        f"it can file an act) and a why.")
    return errs


def _check_organ_colors(organs: Mapping[str, Any], colors: Mapping[str, str]) -> list[str]:
    """Rule 9: every registered organ has a distinct non-grey #rrggbb color in ORGAN_COLORS (Inner Sky + Mind view),
    separated by at least MIN_PAIRWISE_DELTA_E in CIE Lab (and > MIN_PURSUIT_DELTA_E from pursuit)."""
    errs: list[str] = []
    if not colors:
        return [f"ORGAN_COLORS in {INNER_SKY_CORE} could not be parsed or is empty."]
    seen_hex: dict[str, str] = {}
    valid_registered: list[tuple[str, str]] = []
    for organ in sorted(organs):
        val = colors.get(organ)
        if not val:
            errs.append(f"organ {organ!r} has no color in ORGAN_COLORS ({INNER_SKY_CORE}) and would draw grey in Inner Sky and Mind. Fix: add a distinct #rrggbb color.")
        elif not _HEX_COLOR_RE.match(str(val)):
            errs.append(f"organ {organ!r} in ORGAN_COLORS ({INNER_SKY_CORE}) has invalid color {val!r}; expected #rrggbb.")
        else:
            norm = str(val).lower()
            if norm in FALLBACK_GREY_COLORS:
                errs.append(f"organ {organ!r} in ORGAN_COLORS ({INNER_SKY_CORE}) uses fallback grey {val!r}; pick a distinct non-grey color.")
            elif norm in seen_hex:
                errs.append(f"organ {organ!r} in ORGAN_COLORS ({INNER_SKY_CORE}) reuses color {val!r} already assigned to {seen_hex[norm]!r}; pick a distinct color.")
            else:
                seen_hex[norm] = organ
                valid_registered.append((organ, norm))
    for i, (o1, c1) in enumerate(valid_registered):
        for o2, c2 in valid_registered[i + 1:]:
            de = _delta_e(c1, c2)
            if "pursuit" in (o1, o2) and de <= MIN_PURSUIT_DELTA_E:
                errs.append(f"ORGAN_COLORS ({INNER_SKY_CORE}): {o1!r} ({c1}) and {o2!r} ({c2}) are too close to pursuit (CIE Lab ΔE={de:.1f} <= {MIN_PURSUIT_DELTA_E:.0f}).")
            elif de < MIN_PAIRWISE_DELTA_E:
                errs.append(f"ORGAN_COLORS ({INNER_SKY_CORE}): {o1!r} ({c1}) and {o2!r} ({c2}) are too close (CIE Lab ΔE={de:.1f} < {MIN_PAIRWISE_DELTA_E:.1f}).")
    stale = sorted(set(colors) - set(organs) - {"unregistered"})
    for s in stale:
        errs.append(f"ORGAN_COLORS ({INNER_SKY_CORE}) names unknown organ {s!r}; remove it.")
    return errs


def _base_chronology_since(base_registry: Optional[Mapping[str, Any]], section: str, kind: str) -> Optional[date]:
    if not isinstance(base_registry, Mapping):
        return None
    chron = base_registry.get("chronology")
    if not isinstance(chron, Mapping):
        return None
    bucket = chron.get(section)
    if not isinstance(bucket, Mapping):
        return None
    entry = bucket.get(kind)
    if isinstance(entry, Mapping) and type(entry.get("since")) is date:
        return entry["since"]
    return None


def _check_chronology(inp: Inputs, reg: Mapping[str, Any]) -> list[str]:
    """Rule 10: every active TemporalSourceKind declares its chronology disposition in organs.yaml."""
    chron = reg.get("chronology")
    if not isinstance(chron, Mapping):
        return [f"{REGISTRY}: missing top-level 'chronology' block (arcs, folded, experience_only)."]
    arcs_map = chron.get("arcs") or {}
    folded_map = chron.get("folded") or {}
    exp_map = chron.get("experience_only") or {}
    if not all(isinstance(m, Mapping) for m in (arcs_map, folded_map, exp_map)):
        return [f"{REGISTRY}: chronology.arcs, chronology.folded and chronology.experience_only must be maps."]
    errs: list[str] = []
    retired = set(inp.retired_kinds or ())
    active = set(inp.temporal_kinds) - retired
    arc_kinds = set(inp.arc_kinds or ())
    buckets = (("arcs", arcs_map), ("folded", folded_map), ("experience_only", exp_map))
    owners: dict[str, list[str]] = {}
    for bname, bmap in buckets:
        for kind in bmap:
            owners.setdefault(str(kind), []).append(bname)
    for kind in sorted(active):
        own = owners.get(kind, [])
        if not own:
            errs.append(f"TemporalSourceKind {kind!r} has no chronology disposition in {REGISTRY}. Fix: add it under chronology.arcs, chronology.folded, or chronology.experience_only (see .agents/wiki/mind-surfaces.md).")
        elif len(own) > 1:
            errs.append(f"TemporalSourceKind {kind!r} appears in multiple chronology buckets ({', '.join(own)}) in {REGISTRY}; pick one.")
    for kind in sorted(set(owners) - active):
        why = "is retired (mind_map.yaml retired_kinds)" if kind in retired else "is not a TemporalSourceKind"
        errs.append(f"chronology.{owners[kind][0]}.{kind} in {REGISTRY} {why}; remove it.")
    for kind, target in sorted(arcs_map.items()):
        if str(target) not in arc_kinds:
            errs.append(f"chronology.arcs.{kind} in {REGISTRY} names unknown ArcKind {target!r}.")
    for kind, role in sorted(folded_map.items()):
        if str(role) not in FOLDED_ROLES:
            errs.append(f"chronology.folded.{kind} in {REGISTRY} has role {role!r}; expected one of {', '.join(sorted(FOLDED_ROLES))}.")
    for kind, entry in sorted(exp_map.items()):
        entry = entry if isinstance(entry, Mapping) else {}
        cat = str(entry.get("category") or "")
        if cat not in EXPERIENCE_ONLY_CATEGORIES:
            errs.append(f"chronology.experience_only.{kind} in {REGISTRY} has category {cat!r}; expected one of {', '.join(sorted(EXPERIENCE_ONLY_CATEGORIES))}.")
        why_text = str(entry.get("why") or "")
        if not _reason(why_text):
            errs.append(f"chronology.experience_only.{kind} in {REGISTRY} has no why; say why it stays experience-only.")
        if "as_of" in entry and type(entry.get("as_of")) is not date:
            errs.append(f"chronology.experience_only.{kind} in {REGISTRY} has invalid as_of; expected unquoted YYYY-MM-DD.")
        elif _QUOTED_COUNT_RE.search(why_text) and type(entry.get("as_of")) is not date:
            errs.append(f"chronology.experience_only.{kind} in {REGISTRY} quotes a live count/rate in why and needs as_of: YYYY-MM-DD (unquoted).")
        if cat == "deferred_arc":
            since = entry.get("since")
            until = entry.get("until")
            if type(since) is not date:
                errs.append(f"chronology.experience_only.{kind} in {REGISTRY} is deferred_arc and needs since: YYYY-MM-DD (unquoted, first deferral date).")
            if type(until) is not date:
                errs.append(f"chronology.experience_only.{kind} in {REGISTRY} is deferred_arc and needs until: YYYY-MM-DD (unquoted).")
            elif until < inp.today:
                errs.append(f"chronology.experience_only.{kind} in {REGISTRY} deferred_arc expired on {until.isoformat()}; promote it, reclassify it, or review and renew until.")
            if type(since) is date and type(until) is date:
                base_since = _base_chronology_since(inp.base_registry, "experience_only", kind)
                if base_since is not None and since != base_since:
                    errs.append(f"chronology.experience_only.{kind} in {REGISTRY} changed since from {base_since.isoformat()} to {since.isoformat()}; since is immutable once set (renew until, never reset since).")
                if since > until:
                    errs.append(f"chronology.experience_only.{kind} in {REGISTRY} has since ({since.isoformat()}) after until ({until.isoformat()}).")
                elif (until - since).days > MAX_DEFERRED_DAYS_WITHOUT_ISSUE and not (isinstance(entry.get("issue"), int) and not isinstance(entry.get("issue"), bool) and entry["issue"] > 0):
                    errs.append(f"chronology.experience_only.{kind} in {REGISTRY} has been deferred {(until - since).days}d since {since.isoformat()} (> {MAX_DEFERRED_DAYS_WITHOUT_ISSUE}d); link a tracked GitHub issue: <number>.")
    planned = chron.get("planned_promotions")
    if planned is not None:
        if not isinstance(planned, Mapping):
            errs.append(f"{REGISTRY}: chronology.planned_promotions must be a map.")
        else:
            for kind, entry in sorted(planned.items()):
                entry = entry if isinstance(entry, Mapping) else {}
                if kind not in folded_map:
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} must name a kind currently in chronology.folded.")
                if not _reason(entry.get("target_arc")):
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} needs a target_arc name.")
                if not _reason(entry.get("why")):
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} needs a why.")
                since = entry.get("since")
                until = entry.get("until")
                if type(since) is not date:
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} needs since: YYYY-MM-DD (unquoted, first planned date).")
                if type(until) is not date:
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} needs until: YYYY-MM-DD (unquoted).")
                elif until < inp.today:
                    errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} expired on {until.isoformat()}; promote it, remove it, or renew until.")
                if type(since) is date and type(until) is date:
                    base_since = _base_chronology_since(inp.base_registry, "planned_promotions", kind)
                    if base_since is not None and since != base_since:
                        errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} changed since from {base_since.isoformat()} to {since.isoformat()}; since is immutable once set (renew until, never reset since).")
                    if since > until:
                        errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} has since ({since.isoformat()}) after until ({until.isoformat()}).")
                    elif (until - since).days > MAX_DEFERRED_DAYS_WITHOUT_ISSUE and not (isinstance(entry.get("issue"), int) and not isinstance(entry.get("issue"), bool) and entry["issue"] > 0):
                        errs.append(f"chronology.planned_promotions.{kind} in {REGISTRY} has waited {(until - since).days}d since {since.isoformat()} (> {MAX_DEFERRED_DAYS_WITHOUT_ISSUE}d); link a tracked GitHub issue: <number>.")
    unproven_arcs = chron.get("unproven_arcs")
    if unproven_arcs is not None:
        if not isinstance(unproven_arcs, Mapping):
            errs.append(f"{REGISTRY}: chronology.unproven_arcs must be a map.")
        else:
            active_arc_kinds = {str(v) for v in arcs_map.values()} | {"attention"}
            for akind, entry in sorted(unproven_arcs.items()):
                entry = entry if isinstance(entry, Mapping) else {}
                if akind not in active_arc_kinds:
                    errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} is not an active ArcKind in chronology.arcs.")
                if not _reason(entry.get("why")):
                    errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} needs a why.")
                since = entry.get("since")
                until = entry.get("until")
                if type(since) is not date:
                    errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} needs since: YYYY-MM-DD (unquoted).")
                if type(until) is not date:
                    errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} needs until: YYYY-MM-DD (unquoted).")
                elif until < inp.today:
                    errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} expired on {until.isoformat()}; verify live rows or renew until.")
                if type(since) is date and type(until) is date:
                    base_since = _base_chronology_since(inp.base_registry, "unproven_arcs", akind)
                    if base_since is not None and since != base_since:
                        errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} changed since from {base_since.isoformat()} to {since.isoformat()}; since is immutable once set.")
                    if since > until:
                        errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} has since ({since.isoformat()}) after until ({until.isoformat()}).")
                    elif (until - since).days > MAX_DEFERRED_DAYS_WITHOUT_ISSUE and not (isinstance(entry.get("issue"), int) and not isinstance(entry.get("issue"), bool) and entry["issue"] > 0):
                        errs.append(f"chronology.unproven_arcs.{akind} in {REGISTRY} has waited {(until - since).days}d since {since.isoformat()} (> {MAX_DEFERRED_DAYS_WITHOUT_ISSUE}d); link a tracked GitHub issue: <number>.")
    if inp.code_retired_kinds is not None:
        code_ret = set(inp.code_retired_kinds)
        for kind in sorted(retired - code_ret):
            errs.append(f"retired kind {kind!r} in {mind_map.MAP} is not in orion.temporal_self.sources.RETIRED_KINDS; keep retired kinds in lockstep.")
        for kind in sorted(code_ret - retired):
            errs.append(f"retired kind {kind!r} in orion.temporal_self.sources.RETIRED_KINDS is not in {mind_map.MAP} retired_kinds.")
    if inp.source_query_kinds is not None:
        for kind in sorted(retired & set(inp.source_query_kinds)):
            errs.append(f"retired kind {kind!r} still has an active SourceQuery in {TEMPORAL_SELF_SOURCES}; remove the producer before retiring it.")
    if inp.arc_source_kinds is not None:
        reg_arcs = {str(k): str(v) for k, v in arcs_map.items()}
        for kind in sorted(set(inp.arc_source_kinds) | set(reg_arcs)):
            want, got = inp.arc_source_kinds.get(kind), reg_arcs.get(kind)
            if want != got:
                errs.append(f"chronology.arcs.{kind} in {REGISTRY} ({got!r}) disagrees with orion.temporal_self.arcs.ARC_SOURCE_KINDS ({want!r}); keep them in lockstep.")
    if inp.folded_source_kinds is not None:
        reg_folded = {str(k): str(v) for k, v in folded_map.items()}
        for kind in sorted(set(inp.folded_source_kinds) | set(reg_folded)):
            want, got = inp.folded_source_kinds.get(kind), reg_folded.get(kind)
            if want != got:
                errs.append(f"chronology.folded.{kind} in {REGISTRY} ({got!r}) disagrees with orion.temporal_self.arcs.FOLDED_SOURCE_KINDS ({want!r}); keep them in lockstep.")
    if inp.experience_only_kinds is not None:
        code_exp = set(inp.experience_only_kinds)
        reg_exp = set(exp_map)
        for kind in sorted(code_exp - reg_exp):
            errs.append(f"TemporalSourceKind {kind!r} is in orion.temporal_self.sources.EXPERIENCE_ONLY_KINDS but not in {REGISTRY} chronology.experience_only; keep them in lockstep.")
        for kind in sorted(reg_exp - code_exp):
            errs.append(f"TemporalSourceKind {kind!r} is in {REGISTRY} chronology.experience_only but not in orion.temporal_self.sources.EXPERIENCE_ONLY_KINDS; keep them in lockstep.")
    return errs


def _check_body_atlas_declared(inp: Inputs) -> list[str]:
    """Rule 11: Body Atlas declared host placements and postgres_table_writers services point to real services."""
    declared = inp.body_atlas_declared or {}
    errs: list[str] = []
    folders = {normalize_node(s) for s in inp.services}
    compose = {normalize_node(s) for s in declared.get("compose_services") or ()}
    valid_host = folders | compose
    for src, svc in declared.get("host_services") or ():
        if normalize_node(svc) not in valid_host:
            errs.append(f"{src} names service {svc!r}, which has no folder under services/ and no compose service in services/*/docker-compose*.yml.")
    for src, svc in declared.get("writer_services") or ():
        if normalize_node(svc) not in folders:
            errs.append(f"{src} names service {svc!r}, which has no folder under services/.")
    return errs


def check(inp: Inputs) -> list[str]:
    reg = inp.registry or {}
    organs: Mapping[str, Any] = reg.get("organs") or {}
    if not organs:
        return [f"{REGISTRY}: no organs"]
    errors: list[str] = []
    for key in ("exempt_families", "exempt_workflows", "exempt_channels"):
        for item, why in (reg.get(key) or {}).items():
            if not _reason(why):
                errors.append(f"{key}.{item} in {REGISTRY} has no reason; an exemption always says why.")

    # 1. families
    fam_owners = _owners(organs, "families")
    errors += _covered("family", inp.families, fam_owners, reg.get("exempt_families") or {}, FAMILIES)
    errors += _unknown("family", fam_owners, reg.get("exempt_families") or {}, inp.families)
    # 2. workflows
    wf_owners = _owners(organs, "workflows")
    errors += _covered("workflow", inp.workflows, wf_owners, reg.get("exempt_workflows") or {},
                       "DurableWorkflowV1 in orion/schemas/durable_run.py")
    errors += _unknown("workflow", wf_owners, reg.get("exempt_workflows") or {}, inp.workflows)
    # 3. intention source adapters (no exemption: an adapter is a source of Prime's intentions by definition)
    src_owners = _owners(organs, "intention_sources")
    errors += _covered("intention source adapter", inp.intention_sources, src_owners, {}, INTENTION_SOURCES + "/")
    errors += _unknown("intention source adapter", src_owners, {}, inp.intention_sources)
    # 4. temporal source kinds, and an emit exemption for organs that emit nothing
    kind_owners = _owners(organs, "temporal_sources")
    errors += _covered("TemporalSourceKind", inp.temporal_kinds, kind_owners, {}, "orion/schemas/temporal_self.py")
    errors += _unknown("TemporalSourceKind", kind_owners, {}, inp.temporal_kinds)
    for name, spec in organs.items():
        spec = spec or {}
        if spec.get("temporal_sources") and spec.get("exempt_emit"):
            errors.append(f"organ {name!r} both emits and is exempt from emitting; drop exempt_emit.")
        if spec.get("reads_now") and spec.get("exempt_read"):
            errors.append(f"organ {name!r} both names reads_now and is exempt from reading; drop exempt_read.")
        if not spec.get("temporal_sources") and not _reason(spec.get("exempt_emit")):
            errors.append(f"organ {name!r} emits no TemporalSourceKind and has no exempt_emit reason. Emit through "
                          f"the experience contract (a TemporalSourceKind + a reader in temporal_self_sources.py), "
                          f"or write the exemption in {REGISTRY}.")
        # 5. read-back
        reads = spec.get("reads_now")
        if reads:
            path = inp.repo_root / str(reads)
            if not path.is_file():
                errors.append(f"organ {name!r}: reads_now {reads} does not exist.")
            else:
                did_read, did_record = _reads_the_now(path)
                if not did_read:
                    errors.append(f"organ {name!r}: reads_now {reads} neither imports {NOW_MODULE} nor uses "
                                  f"{NOW_ROUTE} in code; read the now there, or set reads_now: null with an "
                                  f"exempt_read reason.")
                elif not did_record:
                    errors.append(f"organ {name!r}: reads_now {reads} reads the now but records no cites (no "
                                  f"record_use, no {USE_ROUTE} in code); CLAUDE.md asks for both.")
        elif not _reason(spec.get("exempt_read")):
            errors.append(f"organ {name!r} has no reads_now module and no exempt_read reason. Read GET {NOW_ROUTE} "
                          f"at the organ's next run and record cites, or write the exemption in {REGISTRY}.")
    # 6. channels added since the merge base
    if inp.channels_base is not None:
        added = sorted(set(inp.channels_now) - set(inp.channels_base))
        ch_owners = _owners(organs, "channels")
        errors += _covered("channel", added, ch_owners, reg.get("exempt_channels") or {},
                           f"added to {CHANNELS} since the merge base with {inp.base_ref}")
    # Stale channel entries are checked against every current channel, base or not.
    errors += _unknown("channel", _owners(organs, "channels"), reg.get("exempt_channels") or {}, inp.channels_now)
    # 7. acts
    errors += _check_acts(inp, organs)
    # 8. the mind map
    if inp.mind is not None:
        errors += mind_map.check_map(inp.mind, reg, inp.writers, channels=inp.channels_now, services=inp.services,
                                     root=inp.repo_root, producers=inp.producers)
    # 9. Inner Sky / Mind organ colors
    if inp.organ_colors is not None:
        errors += _check_organ_colors(organs, inp.organ_colors)
    # 10. Chronology arc vs. experience-only disposition
    if inp.arc_kinds is not None:
        errors += _check_chronology(inp, reg)
    # 11. Body Atlas declared-config service integrity
    if inp.body_atlas_declared is not None:
        errors += _check_body_atlas_declared(inp)
    return errors


def new_exemptions(inp: Inputs) -> list[str]:
    """Exemptions present now and absent at the merge base: what a reviewer must read."""
    def flat(reg: Mapping[str, Any]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key in ("exempt_families", "exempt_workflows", "exempt_channels"):
            for item, why in ((reg or {}).get(key) or {}).items():
                out[f"{key}.{item}"] = str(why)
        for name, spec in ((reg or {}).get("organs") or {}).items():
            for key in ("exempt_emit", "exempt_read", "exempt_acts", "owed_acts"):
                if (spec or {}).get(key):
                    out[f"organs.{name}.{key}"] = str(spec[key])
            for actor, entry in ((spec or {}).get("retired_acts") or {}).items():
                out[f"organs.{name}.retired_acts.{actor}"] = str(entry)
        for actor, entry in ((reg or {}).get("unproven_acts") or {}).items():
            out[f"unproven_acts.{actor}"] = f"until {entry['until']}: {entry['why']}" if isinstance(entry, Mapping) and {"until", "why"} <= set(entry) else str(entry)
        chron = (reg or {}).get("chronology")
        if isinstance(chron, Mapping):
            exp = chron.get("experience_only")
            if isinstance(exp, Mapping):
                for kind, entry in exp.items():
                    if isinstance(entry, Mapping) and {"category", "why"} <= set(entry):
                        meta = str(entry["category"])
                        if isinstance(entry.get("since"), date) and isinstance(entry.get("until"), date):
                            meta += f" since {entry['since']} -> until {entry['until']} ({(entry['until'] - entry['since']).days}d)"
                        elif "until" in entry:
                            meta += f" until {entry['until']}"
                        if "as_of" in entry:
                            meta += f" as_of {entry['as_of']}"
                        out[f"chronology.experience_only.{kind}"] = f"[{meta}] {entry['why']}"
                    else:
                        out[f"chronology.experience_only.{kind}"] = str(entry)
            planned = chron.get("planned_promotions")
            if isinstance(planned, Mapping):
                for kind, entry in planned.items():
                    if isinstance(entry, Mapping) and {"target_arc", "until", "why"} <= set(entry):
                        span = (f" since {entry['since']} -> until {entry['until']} ({(entry['until'] - entry['since']).days}d)"
                                if isinstance(entry.get("since"), date) and isinstance(entry.get("until"), date)
                                else f" until {entry['until']}")
                        out[f"chronology.planned_promotions.{kind}"] = f"[-> {entry['target_arc']}{span}] {entry['why']}"
                    else:
                        out[f"chronology.planned_promotions.{kind}"] = str(entry)
            unproven = chron.get("unproven_arcs")
            if isinstance(unproven, Mapping):
                for akind, entry in unproven.items():
                    if isinstance(entry, Mapping) and {"until", "why"} <= set(entry):
                        span = (f"since {entry['since']} -> until {entry['until']} ({(entry['until'] - entry['since']).days}d)"
                                if isinstance(entry.get("since"), date) and isinstance(entry.get("until"), date)
                                else f"until {entry['until']}")
                        out[f"chronology.unproven_arcs.{akind}"] = f"[{span}] {entry['why']}"
                    else:
                        out[f"chronology.unproven_arcs.{akind}"] = str(entry)
        return out

    if inp.base_registry is None:
        return []
    old, now = flat(inp.base_registry), flat(inp.registry)
    old.update(mind_map.exemptions(inp.base_mind or {}))
    now.update(mind_map.exemptions(inp.mind or {}))
    return [f"{k}: {v}" for k, v in sorted(now.items()) if old.get(k) != v]


def dropped_acts(inp: Inputs) -> list[str]:
    """Actors and debts the registry named at the merge base and names no more: the reviewer's only sight of them."""
    def flat(reg: Optional[Mapping[str, Any]]) -> set[str]:
        out: set[str] = set()
        for name, spec in ((reg or {}).get("organs") or {}).items():
            out |= {f"act {a} ({name})" for key in ("acts", "retired_acts") for a in (spec or {}).get(key) or []}
            if (spec or {}).get("owed_acts"):
                out.add(f"owed_acts of {name}")
        return out

    return sorted(flat(inp.base_registry) - flat(inp.registry)) if inp.base_registry else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="origin/main", help="ref new channels and new exemptions are diffed against")
    ap.add_argument("--require-base", action="store_true",
                    help="fail (not skip rule 6) when there is no merge base with --base; CI sets it")
    args = ap.parse_args(argv)
    inp = gather(REPO_ROOT, args.base)
    errors = check(inp)
    if args.require_base and inp.channels_base is None:
        errors.append(f"no merge base with {args.base}: the new-channel rule (6) and the owed_acts limit (7) cannot run. Fetch it "
                      f"(git fetch origin main; CI checks out with fetch-depth: 0).")
    for n in inp.notes:
        print(f"check_integration_seam: note: {n}")
    fresh = new_exemptions(inp)
    if fresh:
        print(f"check_integration_seam: {len(fresh)} new or changed exemption(s) since the merge base -- a reviewer reads each:")
        for line in fresh:
            print(f"  {line}")
    for line in dropped_acts(inp):
        print(f"check_integration_seam: gone since the merge base -- a reviewer reads each: {line}")
    if errors:
        print(f"check_integration_seam: FAIL ({len(errors)} problem(s))", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        print("CLAUDE.md 'Integration gate': fix the registry or write the exemption; do not argue with it in prose.",
              file=sys.stderr)
        return 1
    organs = (inp.registry.get("organs") or {})
    print(f"check_integration_seam: OK ({len(organs)} organs; {len(inp.families)} families, {len(inp.workflows)} "
          f"workflows, {len(inp.intention_sources)} intention adapters, {len(inp.temporal_kinds)} source kinds covered; "
          f"{sum('acts' in (s or {}) for s in organs.values())} organs act under {len(inp.act_scan.actors)} actors, "
          f"{sum('owed_acts' in (s or {}) for s in organs.values())} owe acts, "
          f"{sum('exempt_acts' in (s or {}) for s in organs.values())} never act; "
          f"{len((inp.mind or {}).get('parts') or {})} parts of the mind, {len((inp.mind or {}).get('exempt_parts') or {})} organs in none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
