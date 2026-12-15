"""Rung 4: which jobs of a viable system the body atlas shows a part doing, by rule, by
Juniper's confirmation, or by Orion's claim.

Design: ``docs/superpowers/specs/2026-10-30-self-now-capacities-vsm-design.md`` (Stafford Beer's
Viable System Model: S1 operations, S2 coordination, S3 control, S3* audit, S4 intelligence,
S5 identity, the algedonic line), plus ``metabolism`` (the body economy; Juniper's decision 2,
claims only). Three rules decide a role; the rest of the jobs print "no rule" plus a gap line
written here, never by Orion. Pure: nothing here reads or writes a file. Patch 2 adds the inputs
``claims.py`` loads: Juniper's confirmations (``config/body_atlas/vsm_confirmed.yaml``), Orion's
claims and disputes, and the capacity sentences Orion writes. A confirmation gives a role. Since
2026-11-04 (``CLAIMS_HOLD``, PR #3107) a claim holds its role too, while every read finds the part
live, no rejection by Juniper, no later dispute of Orion's, no rule result saying "not this job"
(an R-server or R-collector near miss is "not S2"), and code's evidence check passing
(``claims.recheck`` -> ``claims.check_evidence``: every id the claim names on a live flow of the
part, and the wiring fitting the job, ``EVIDENCE_SHAPES``). It prints EVIDENCE-CHECKED (code, not
Juniper) and covers the job's "no part is shown" gap lines like a confirmation. S5 never holds by
code. Nothing about that is stored.

Every count uses **live parts only**: a ``service`` or ``endpoint`` part with status ``live``,
operator ids (``operator:...``) excluded. Transient smokes and probes are never live. A channel's
producers are the live sources of ``signals`` flows that carry it; its readers are the live
targets. A **reply** from R to P is a ``signals`` flow R -> P carrying at least one channel that
is not the census (a health heartbeat back is not an answer; a causal-only flow names no channel).

Rules (all knobs are the constants below):

* **R-boundary-in** (S1 outside contact): a live camera's ``sees_through`` flows, and every live
  endpoint whose id prefix (``http`` in ``http:anthropic``) is not another part's name, i.e. not
  a service's own sub-id on the bus (``orion-mesh-guardian:gpu-watch``).
* **R-matchmaker** (S2): a part is the only live reader of a non-census channel with
  >= FANIN_MIN_PRODUCERS live producers from >= FANIN_MIN_ORGANS organs and replies to at least
  one of them, AND is the only live reader of a second channel whose >= SECOND_MIN_PRODUCERS live
  producers share none with the first. Sitting between two disjoint crowds (requesters and the
  workers handed out) is what sets a coordinator apart from a busy server.
* **R-census-reader** (S3* candidate): reads the census and replies to < CENSUS_REPLY_MAX of its
  producers. It shows the part listens to all, not that it samples work.

Near misses (printed so "many call it" is not read as coordination): **R-server**, the
matchmaker's first half alone; **R-collector**, a fan-in reader (sole reader or not) with 0
replies. **R-source**: live, publishes non-census, receives none: an input candidate (the world
or a clock; the rule cannot tell).

Rules v2 (patch 3: the atlas reads HTTP calls and shared Redis keys, ``wire_code.py``). None of
them gives a role; each decides a gap line by evidence:

* **R-wire-seen**: a live service the bus shows silent (no non-census channel) that has a
  ``calls`` flow either way, or writes or reads a shared Redis key part. It is seen; only the
  services left are "unseen" (``gap:s3-unseen``; it clears when none is left).
* **R-broadcast-key**: a Redis key part with >= 1 live writer and >= BROADCAST_MIN_READERS live
  readers in >= FANIN_MIN_ORGANS organs: state read straight by many, past the bus. Printed on
  the algedonic line; the rule cannot tell pain from news, so it is never a role. With the atlas
  reading Redis, "strain is not in the atlas" (``gap:algedonic-unseen``) is replaced by
  ``gap:algedonic-none``, which only Juniper's confirmation of an algedonic part covers.
* **S4 <-> S3 link**: with a confirmed S4 part and a confirmed S3 part, the atlas checks for a
  link each way (a non-census channel, an HTTP call, or a Redis key one writes and the other
  reads). ``gap:s4-to-s3`` clears only when some pair has both. With no confirmed pair it says
  the link cannot be checked yet.

**Census**: channels sorted by the share of live parts that publish them; the census is every
channel above the largest drop among the top CENSUS_TOP_N shares. No fixed percentage, no list.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from datetime import date as Date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from orion.body_atlas.model import BodyAtlasV1

# Bump when gap ids, gap wording rules, or which gaps exist change — reminiscence gap-diff
# compares then≠now and prints a "rules_version" note so opened/closed is not read as body progress.
RULES_VERSION = "v3"  # PR #4552: gap:s2-inside-organ:<bare> per matchmaker; rules_version wired into gaps_lines
CENSUS_TOP_N = 10
# dig._gap_wire_tells falls back on these two ids when CapacityReadingV1.wires is None
# (read_capacities stores wires=None when wires.read is False). Rename only with that helper.
GAP_ALGEDONIC_UNSEEN = "gap:algedonic-unseen"
GAP_ALGEDONIC_NONE = "gap:algedonic-none"
FANIN_MIN_PRODUCERS = 5
FANIN_MIN_ORGANS = 2
SECOND_MIN_PRODUCERS = 3
CENSUS_REPLY_MAX = 0.10
BROADCAST_MIN_READERS = 3
OPERATOR_PREFIX = "operator:"
# 2026-11-04, Juniper (#3107): a claim whose evidence check passes on this read holds its role (EVIDENCE-CHECKED). False
# puts back the old reading (a claim is "unconfirmed" and holds nothing until Juniper confirms).
CLAIMS_HOLD = True

Job = Literal["S1", "S2", "S3", "S3*", "S4", "S5", "algedonic", "metabolism"]
JOBS: tuple[Job, ...] = ("S1", "S2", "S3", "S3*", "S4", "S5", "algedonic", "metabolism")
JOB_TITLES = {"S1": "operations", "S2": "coordination", "S3": "control", "S3*": "audit",
              "S4": "intelligence", "S5": "identity", "algedonic": "(pain line)", "metabolism": "(economy)"}
# one sentence per capacity; S3* and the algedonic line report under cap:s3 and cap:s5 (design 4)
CAP_JOBS: dict[str, tuple[Job, ...]] = {
    "cap:s1": ("S1",), "cap:s2": ("S2",), "cap:s3": ("S3", "S3*"), "cap:s4": ("S4",),
    "cap:s5": ("S5", "algedonic"), "cap:metabolism": ("metabolism",)}
# gap lines that say "no part is shown doing this job": a confirmed role covers them. The others
# say what the atlas cannot see (HTTP, Redis, S4 -> S3); only a new atlas source clears those.
COVERED_BY_CONFIRMATION = {"gap:s2-none": ("S2", None), "gap:s3star-none": ("S3*", None),
                           "gap:s3star-unconfirmed": ("S3*", None), "gap:s5-unread": ("S5", "service"),
                           "gap:algedonic-none": ("algedonic", None)}


class RoleEvidenceV1(BaseModel):
    """One part holding one job by one rule. ``strength`` is ``rule`` (the rule decides) or
    ``candidate`` (the rule fits but cannot show the whole job)."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    role: Job
    rule: str
    strength: Literal["rule", "candidate", "confirmed", "claimed"]  # claimed: a claim code's evidence check passes
    evidence: list[str] = Field(default_factory=list)  # channels / flows by full id; a claimed role: "<id> (in/out)" or "<path> (file)"
    counts: dict[str, int] = Field(default_factory=dict)


class NearMissV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_id: str
    rule: Literal["R-server", "R-collector"]
    channel: str
    producers: int
    replies: int
    readers: int


class CensusShareV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: str
    publishers: int
    share: float
    census: bool


class JobLineV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: Job
    status: Literal["BY RULE", "CANDIDATE", "CONFIRMED", "EVIDENCE-CHECKED", "NO PART FOUND", "NO RULE"]
    text: str


class GapV1(BaseModel):
    """A job the atlas does not show any part doing. Written by code; Orion cannot remove one."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str
    job: Job
    text: str


class BroadcastKeyV1(BaseModel):
    """R-broadcast-key: a Redis key written by few and read straight by many (never a role)."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    writers: list[str]
    readers: list[str]
    reader_organs: int


class WiresV1(BaseModel):
    """What the atlas reads past the bus: HTTP calls and shared Redis keys (patch 3)."""

    model_config = ConfigDict(extra="forbid")

    read: bool  # the atlas holds any calls flow or Redis key part (a past or bus-only atlas: no)
    calls: int = 0  # caller -> callee pairs (a pair that also signals counts once)
    callees: int = 0
    keys: int = 0  # shared Redis key parts
    private_keys: int = 0  # keys only one service touches (not parts)
    dynamic_services: int = 0  # services with a Redis key that is not an exact string (e.g. the bus's rate buckets)
    seen_by_wire: list[str] = Field(default_factory=list)  # R-wire-seen: bus-silent, seen by HTTP / Redis
    broadcast: list[BroadcastKeyV1] = Field(default_factory=list)  # R-broadcast-key
    s4_s3: list[str] = Field(default_factory=list)  # confirmed S4 <-> S3 links found, one line each


class OrganMixV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organ_id: str
    name: str | None = None
    size: int
    roles: dict[str, list[str]] = Field(default_factory=dict)  # job -> part ids


class ConfirmationV1(BaseModel):
    """Juniper's word on one role of one part (``config/body_atlas/vsm_confirmed.yaml``)."""

    model_config = ConfigDict(extra="forbid")

    part: str  # part name, e.g. orion-durable-runs
    role: Job
    date: Date  # YAML reads 2026-11-01 as a date; a quoted string parses too
    note: str = ""


class S5SharedV1(BaseModel):
    """Decision 3: S5 (identity, policy) is shared with Juniper, citing her sign-off files."""

    model_config = ConfigDict(extra="forbid")

    who: str
    signoff_files: list[str]
    decided: Date


class VsmConfirmedV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmed: list[ConfirmationV1] = Field(default_factory=list)
    rejected: list[ConfirmationV1] = Field(default_factory=list)
    s5_shared_with: S5SharedV1 | None = None


class CapacityClaimV1(BaseModel):
    """One line of Orion's claims ledger. ``dispute`` argues with a rule result; it changes nothing.
    ``withdraw`` takes back Orion's earlier claim of that job for that part."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    role: Job
    kind: Literal["claim", "dispute", "withdraw"]
    because: str
    cites: list[str]  # the part's flows (other end or channel) and repo files the because names
    at: str
    dig: str


class CapacityV1(BaseModel):
    """One capacity sentence in Orion's words. The latest line per ``cap_id`` is the one that reads."""

    model_config = ConfigDict(extra="forbid")

    cap_id: str
    sentence: str
    because: str
    cites: list[str]  # role holders (part names) or Juniper's sign-off files the text names
    at: str
    dig: str
    replaces: str | None = None  # ``at`` of the line it supersedes


class EvidenceCheckV1(BaseModel):
    """Code's check of one claim against this read's atlas (``claims.check_evidence``). ``holds``:
    every reference the claim names is on a live flow of the part and the flows fit the job's
    shape (``EVIDENCE_SHAPES``). Code, not Juniper: never a confirmation."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    role: Job
    at: str  # ``at`` of the claim line it checked
    holds: bool
    held: list[str] = Field(default_factory=list)  # references that resolve, with their direction
    failed: list[str] = Field(default_factory=list)  # "<ref>: <why>", and a shape miss last


# What the cited wiring must show, beyond resolving, before code counts a claim (``claims.py``).
# Direction is the part's own: "out" = it sends, calls or writes; "in" = it receives or reads.
EVIDENCE_SHAPES: dict[str, str] = {
    "S1": "any live flow of the part",
    "S2": "a flow in and a flow out (it hears the parts it coordinates and answers them)",
    "S3": "a flow out to a live part, or a channel a live part reads (control acts on others; a table write is not)",
    "S3*": "R-census-reader finds it listening to the whole body, and it cites a flow out to a live part (it reports back)",
    "S4": "a flow out to a live part, or a channel a live part reads (what it sees reaches a part that acts)",
    "S5": "never: S5 is shared with Juniper (decision 3), so only she confirms an S5 claim",
    "algedonic": "it writes a Redis key R-broadcast-key finds (read straight by many, past the bus)",
    "metabolism": "any live flow of the part",
}


class ClaimViewV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    part_id: str
    role: Job
    kind: Literal["claim", "dispute"]
    # evidence-checked: holds its role on this read. The rest hold nothing; each says why.
    # "rule gives it": the claim checks, but a rule already gives the part that job (the rule shows).
    # "unconfirmed": S5 (Juniper's), or CLAIMS_HOLD off.
    status: Literal["evidence-checked", "unconfirmed", "confirmed", "rejected", "part not live now",
                    "evidence does not hold", "rule says no", "disputed", "rule gives it", "rule holds", "rule gone"]
    because: str
    at: str
    failed: list[str] = Field(default_factory=list)  # for "evidence does not hold": which reference, and why


class CapacityViewV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cap_id: str
    status: Literal["written", "stale", "not written", "gap"]
    holders: list[str]  # who may be cited today
    sentence: str | None = None
    text: str  # what prints


class CapacityReadingV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["capacity_reading.v1"] = "capacity_reading.v1"
    atlas_as_of: str
    rules_version: str = RULES_VERSION
    live_parts: int
    census: list[CensusShareV1]
    roles: list[RoleEvidenceV1]
    near_misses: list[NearMissV1]
    sources: list[str]  # R-source: input candidates
    silent_services: list[str]  # live services with no bus, HTTP or shared-Redis traffic but the census
    declared: list[str]  # declared facts printed as facts, not rule results (e.g. the runner)
    jobs: list[JobLineV1]
    gaps: list[GapV1]
    organ_mixes: list[OrganMixV1]
    # patch 2 (all empty when nothing was passed in)
    confirmed: list[RoleEvidenceV1] = Field(default_factory=list)
    claimed: list[RoleEvidenceV1] = Field(default_factory=list)  # Orion's claims whose evidence check passes on this read
    s5_shared_with: S5SharedV1 | None = None
    claims: list[ClaimViewV1] = Field(default_factory=list)
    capacities: list[CapacityViewV1] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    wires: WiresV1 | None = None  # rules v2


# --- the index the rules read -----------------------------------------------------------------

def _bare(part_id: str) -> str:
    return part_id.removeprefix("part:")


def live_part_ids(atlas: BodyAtlasV1) -> set[str]:
    return {p.part_id for p in atlas.parts if p.status == "live" and p.kind in ("service", "endpoint")
            and not p.name.startswith(OPERATOR_PREFIX)}


class _Index:
    def __init__(self, atlas: BodyAtlasV1) -> None:
        self.live = live_part_ids(atlas)
        self.organ = {m: o.organ_id for o in atlas.organs for m in o.members}
        self.producers: dict[str, set[str]] = defaultdict(set)
        self.readers: dict[str, set[str]] = defaultdict(set)
        # (source, target) -> channels on that signals flow (live ends only)
        self.pair_channels: dict[tuple[str, str], set[str]] = defaultdict(set)
        for f in atlas.flows:
            if f.relation != "signals" or f.source not in self.live or f.target not in self.live:
                continue
            for ch in f.channels:
                self.producers[ch].add(f.source)
                self.readers[ch].add(f.target)
                self.pair_channels[(f.source, f.target)].add(ch)
        self.census_rows, self.census = _census(self.producers, len(self.live))

    def replies(self, reader: str, producers: set[str]) -> set[str]:
        return {p for p in producers if self.pair_channels.get((reader, p), set()) - self.census}

    def fan_in(self, ch: str, reader: str) -> set[str] | None:
        """The channel's other live producers when they clear the fan-in floor, else None."""
        ps = self.producers[ch] - {reader}
        organs = {self.organ.get(p) for p in ps} - {None}
        if len(ps) >= FANIN_MIN_PRODUCERS and len(organs) >= FANIN_MIN_ORGANS:
            return ps
        return None


def _census(producers: dict[str, set[str]], n_live: int) -> tuple[list[CensusShareV1], set[str]]:
    if not n_live:
        return [], set()
    top = sorted(((len(ps) / n_live, ch) for ch, ps in producers.items()), key=lambda r: (-r[0], r[1]))
    top = top[:CENSUS_TOP_N]
    census: set[str] = set()
    if len(top) >= 2:
        drops = [top[i][0] - top[i + 1][0] for i in range(len(top) - 1)]
        cut = max(range(len(drops)), key=lambda i: (drops[i], -i))  # first of equal drops
        census = {ch for _, ch in top[: cut + 1]}
    rows = [CensusShareV1(channel=ch, publishers=len(producers[ch]), share=round(s, 3), census=ch in census)
            for s, ch in top]
    return rows, census


# --- rules ------------------------------------------------------------------------------------

def rule_boundary_in(atlas: BodyAtlasV1, idx: _Index) -> list[RoleEvidenceV1]:
    out = []
    # an endpoint whose prefix is a service's name is that service's own sub-id on the bus
    services = {p.name for p in atlas.parts if p.kind == "service"}
    sees: dict[str, list[str]] = defaultdict(list)
    for f in atlas.flows:
        if f.relation == "sees_through" and f.target in idx.live:
            sees[f.source].append(_bare(f.target))
    for p in atlas.parts:
        if p.kind == "sensor" and p.status == "live" and sees.get(p.part_id):
            out.append(RoleEvidenceV1(part_id=p.part_id, role="S1", rule="R-boundary-in", strength="rule",
                                      evidence=[f"sees_through -> {t}" for t in sorted(sees[p.part_id])],
                                      counts={"readers": len(sees[p.part_id])}))
        elif (p.part_id in idx.live and p.kind == "endpoint" and ":" in p.name
              and p.name.split(":", 1)[0] not in services):
            to = sorted({_bare(t) for (s, t) in idx.pair_channels if s == p.part_id})
            out.append(RoleEvidenceV1(part_id=p.part_id, role="S1", rule="R-boundary-in", strength="rule",
                                      evidence=[f"endpoint -> {t}" for t in to], counts={"targets": len(to)}))
    return out


def _sole_reader_channels(idx: _Index) -> dict[str, list[str]]:
    by_reader: dict[str, list[str]] = defaultdict(list)
    for ch, rs in idx.readers.items():
        if ch not in idx.census and len(rs) == 1:
            by_reader[next(iter(rs))].append(ch)
    return by_reader


def rule_matchmaker(idx: _Index, *, second_set: bool = True) -> tuple[list[RoleEvidenceV1], list[NearMissV1]]:
    """S2 hits, plus R-server near misses (first half only). ``second_set=False`` drops the
    disjoint-second-crowd clause: only the eval's mutation check uses it."""
    hits, servers = [], []
    for reader, chans in sorted(_sole_reader_channels(idx).items()):
        best = None
        for ch in sorted(chans):
            ps = idx.fan_in(ch, reader)
            if ps is None:
                continue
            reps = idx.replies(reader, ps)
            if not reps:
                continue
            seconds = [c2 for c2 in sorted(chans) if c2 != ch
                       and len(idx.producers[c2] - {reader}) >= SECOND_MIN_PRODUCERS
                       and not (idx.producers[c2] - {reader}) & ps]
            cand = (len(ps), ch, ps, reps, seconds)
            if best is None or (bool(cand[4]), cand[0]) > (bool(best[4]), best[0]):
                best = cand
        if best is None:
            continue
        n, ch, ps, reps, seconds = best
        if seconds or not second_set:
            ev = [f"only reader of {ch}"] + [f"only reader of {c2}" for c2 in seconds[:1]]
            counts = {"requesters": n, "requester_organs": len({idx.organ.get(p) for p in ps} - {None}),
                      "replies": len(reps)}
            if seconds:
                counts["workers"] = len(idx.producers[seconds[0]] - {reader})
            hits.append(RoleEvidenceV1(part_id=reader, role="S2", rule="R-matchmaker", strength="rule",
                                       evidence=ev, counts=counts))
        else:
            servers.append(NearMissV1(part_id=reader, rule="R-server", channel=ch, producers=n,
                                      replies=len(reps), readers=1))
    return hits, servers


def rule_collectors(idx: _Index) -> list[NearMissV1]:
    out = []
    for ch in sorted(idx.readers):
        if ch in idx.census:
            continue
        for reader in sorted(idx.readers[ch]):
            ps = idx.fan_in(ch, reader)
            if ps is not None and not idx.replies(reader, ps):
                out.append(NearMissV1(part_id=reader, rule="R-collector", channel=ch, producers=len(ps),
                                      replies=0, readers=len(idx.readers[ch])))
    return out


def rule_census_reader(idx: _Index) -> list[RoleEvidenceV1]:
    """One row per reader, over every census channel it reads."""
    reads: dict[str, list[str]] = defaultdict(list)
    for ch in sorted(idx.census):
        for reader in idx.readers[ch]:
            reads[reader].append(ch)
    out = []
    for reader, chans in sorted(reads.items()):
        ps = set().union(*(idx.producers[ch] for ch in chans)) - {reader}
        reps = idx.replies(reader, ps)
        if ps and len(reps) / len(ps) < CENSUS_REPLY_MAX:
            out.append(RoleEvidenceV1(part_id=reader, role="S3*", rule="R-census-reader", strength="candidate",
                                      evidence=[f"reads {ch}" for ch in chans],
                                      counts={"producers": len(ps), "replies": len(reps)}))
    return out


def rule_sources(idx: _Index) -> list[str]:
    sends = {s for (s, _), chs in idx.pair_channels.items() if chs - idx.census}
    gets = {t for (_, t), chs in idx.pair_channels.items() if chs - idx.census}
    return sorted(sends - gets)


def silent_services(atlas: BodyAtlasV1, idx: _Index) -> list[str]:
    """Live services with no non-census channel in or out (a causal-only flow names none)."""
    busy = {x for (s, t), chs in idx.pair_channels.items() if chs - idx.census for x in (s, t)}
    return sorted(p.part_id for p in atlas.parts
                  if p.part_id in idx.live and p.kind == "service" and p.part_id not in busy)


def _is_call(f) -> bool:
    return f.relation == "calls" or "declared_url" in f.evidence


def _redis_ids(atlas: BodyAtlasV1) -> set[str]:
    return {p.part_id for p in atlas.parts if p.kind == "store" and p.name.startswith("redis:")}


def wire_links(atlas: BodyAtlasV1) -> dict[str, set[str]]:
    """part -> what the atlas reads of it past the bus: ``calls X``, ``called by X``, ``writes
    redis:K``, ``reads redis:K``."""
    keys = _redis_ids(atlas)
    out: dict[str, set[str]] = defaultdict(set)
    for f in atlas.flows:
        if _is_call(f):
            out[f.source].add(f"calls {_bare(f.target)}")
            out[f.target].add(f"called by {_bare(f.source)}")
        elif f.target in keys and f.relation in ("writes", "reads", "uses"):
            out[f.source].add(f"{f.relation} {_bare(f.target)}")
    return out


def rule_wire_seen(silent: list[str], links: dict[str, set[str]]) -> list[str]:
    """R-wire-seen: the bus-silent live services the atlas sees by an HTTP call or a shared key."""
    return [p for p in silent if links.get(p)]


def rule_broadcast_keys(atlas: BodyAtlasV1, idx: _Index, *, organs_clause: bool = True) -> list[BroadcastKeyV1]:
    """R-broadcast-key. ``organs_clause=False`` drops the reader-organ floor: only the eval's
    mutation check uses it."""
    keys = _redis_ids(atlas)
    writers: dict[str, set[str]] = defaultdict(set)
    readers: dict[str, set[str]] = defaultdict(set)
    for f in atlas.flows:
        if f.target not in keys or f.source not in idx.live:
            continue
        if f.relation == "writes":
            writers[f.target].add(f.source)
        elif f.relation == "reads":
            readers[f.target].add(f.source)
    out = []
    for k in sorted(keys):
        rs = readers.get(k, set()) - writers.get(k, set())
        organs = {idx.organ.get(r) for r in rs} - {None}
        if writers.get(k) and len(rs) >= BROADCAST_MIN_READERS and (len(organs) >= FANIN_MIN_ORGANS or not organs_clause):
            out.append(BroadcastKeyV1(part_id=k, writers=sorted(writers[k]), readers=sorted(rs), reader_organs=len(organs)))
    out.sort(key=lambda b: (-len(b.readers), b.part_id))
    return out


def s4_s3_links(atlas: BodyAtlasV1, idx: _Index, s4: list[str], s3: list[str]) -> dict[tuple[str, str], set[str]]:
    """(a, b) -> how a reaches b, for every confirmed S4/S3 pair, both ways: a non-census channel,
    an HTTP call, or a Redis key a writes and b reads."""
    wrote: dict[str, set[str]] = defaultdict(set)
    read: dict[str, set[str]] = defaultdict(set)
    keys = _redis_ids(atlas)
    for f in atlas.flows:
        if f.target in keys and f.relation == "writes":
            wrote[f.source].add(f.target)
        elif f.target in keys and f.relation == "reads":
            read[f.source].add(f.target)
    for p in atlas.parts:  # a writer that also reads keeps one flow (writes); build names it here
        for name in filter(None, (x.strip() for x in p.facts.get("writers_that_read", "").split(","))):
            if p.part_id in keys:
                read[f"part:{name}"].add(p.part_id)
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    pairs = [(a, b) for a in s4 for b in s3 if a != b] + [(b, a) for a in s4 for b in s3 if a != b]
    by_pair = {(f.source, f.target): f for f in atlas.flows}
    for a, b in pairs:
        chs = idx.pair_channels.get((a, b), set()) - idx.census
        if chs:
            out[(a, b)].add("bus " + sorted(chs)[0])
        f = by_pair.get((a, b))
        if f is not None and _is_call(f):
            out[(a, b)].add("http")
        for k in sorted(wrote.get(a, set()) & read.get(b, set())):
            out[(a, b)].add(_bare(k))
    return out


def declared_runner(atlas: BodyAtlasV1) -> list[str]:
    procs = [p.part_id for p in atlas.parts if p.kind == "process"]  # any status: a declared count
    runs: dict[str, int] = defaultdict(int)
    for f in atlas.flows:
        if f.relation == "runs" and "declared_runner" in f.evidence:
            runs[f.source] += 1
    return [f"{_bare(r)} runs {n} of {len(procs)} declared processes (a declared source, not a rule)"
            for r, n in sorted(runs.items(), key=lambda kv: -kv[1])]


# --- reading ----------------------------------------------------------------------------------

def _names(parts: list[str], k: int) -> str:
    shown = ", ".join(_bare(p) for p in parts[:k])
    return shown + (f" +{len(parts) - k}" if len(parts) > k else "")


def claimable(atlas: BodyAtlasV1) -> dict[str, str]:
    """name -> part id for every part a role can sit on: live, not a host, not an operator id."""
    return {p.name: p.part_id for p in atlas.parts
            if p.status == "live" and p.kind != "host" and not p.name.startswith(OPERATOR_PREFIX)}


def _confirmed_roles(atlas: BodyAtlasV1, vsm: VsmConfirmedV1 | None) -> tuple[list[RoleEvidenceV1], list[str]]:
    if vsm is None:
        return [], []
    parts = claimable(atlas)
    out, notes = [], []
    rejected = {(c.part, c.role) for c in vsm.rejected}
    for c in vsm.confirmed:
        if (c.part, c.role) in rejected:
            notes.append(f"{c.part} {c.role} is both confirmed and rejected in vsm_confirmed.yaml; read as rejected")
        elif c.part not in parts:
            notes.append(f"Juniper confirmed {c.part} {c.role}, but no live part has that name now")
        else:
            out.append(RoleEvidenceV1(part_id=parts[c.part], role=c.role, rule="confirmed", strength="confirmed",
                                      evidence=[f"Juniper confirmed {c.date}" + (f": {c.note}" if c.note else "")]))
    return out, notes


def read_capacities(atlas: BodyAtlasV1, *, second_set: bool = True,
                    vsm: VsmConfirmedV1 | None = None) -> CapacityReadingV1:
    """``vsm``: Juniper's confirmations. A confirmed role holds the job like a rule result does,
    and covers the "no part is shown" gap lines of that job; it never clears an atlas-blind gap."""
    idx = _Index(atlas)
    boundary = rule_boundary_in(atlas, idx)
    s2, servers = rule_matchmaker(idx, second_set=second_set)
    audit = rule_census_reader(idx)
    collectors = rule_collectors(idx)
    bus_silent = silent_services(atlas, idx)
    links = wire_links(atlas)
    keys = _redis_ids(atlas)
    wires = WiresV1(
        read=bool(links) or bool(keys),
        calls=sum(1 for f in atlas.flows if _is_call(f)),
        callees=len({f.target for f in atlas.flows if _is_call(f)}),
        keys=len(keys), private_keys=sum(atlas.redis_private.values()),
        dynamic_services=len(atlas.redis_dynamic),
        seen_by_wire=rule_wire_seen(bus_silent, links),
        broadcast=rule_broadcast_keys(atlas, idx))
    silent = [p for p in bus_silent if p not in set(wires.seen_by_wire)]
    roles = boundary + s2 + audit
    organ_of = {m: o for o in atlas.organs for m in o.members}
    confirmed, notes = _confirmed_roles(atlas, vsm)

    jobs, gaps = [], []
    jobs.append(JobLineV1(job="S1", status="BY RULE" if boundary else "NO PART FOUND",
                          text=("outside contact: " + _names([r.part_id for r in boundary], 8)) if boundary
                          else "R-boundary-in found no live camera or outside endpoint"))
    if s2:
        jobs.append(JobLineV1(job="S2", status="BY RULE", text="; ".join(
            f"{_bare(r.part_id)} ({r.counts['requesters']} requesters / {r.counts.get('workers', 0)} workers, "
            f"replies {r.counts['replies']})" for r in s2)))
    else:
        jobs.append(JobLineV1(job="S2", status="NO PART FOUND", text="R-matchmaker found no part between two crowds"))
        gaps.append(GapV1(gap_id="gap:s2-none", job="S2",
                          text="no part is shown to keep the workers from fighting: R-matchmaker found none"))
    if not wires.read:
        jobs.append(JobLineV1(job="S3", status="NO RULE",
                              text=f"unseen: {len(silent)} live services with no bus traffic but the census"))
        if silent:
            gaps.append(GapV1(gap_id="gap:s3-unseen", job="S3", text=(
                f"I cannot see my own control: {len(silent)} live services show no bus traffic but the census "
                f"({_names(silent, 4)}); the atlas does not read HTTP calls or Redis keys")))
    else:
        jobs.append(JobLineV1(job="S3", status="NO RULE", text=(
            f"named in code past the bus: {len(wires.seen_by_wire)} of {len(bus_silent)} bus-silent services "
            f"(an HTTP call or a shared Redis key); unseen: {len(silent)}" + (f" ({_names(silent, 3)})" if silent else ""))))
        if silent:
            gaps.append(GapV1(gap_id="gap:s3-unseen", job="S3", text=(
                f"I cannot see my own control: {len(silent)} live services show no bus traffic, and their code "
                f"names no HTTP call and no shared Redis key ({_names(silent, 4)})")))
    if audit:
        jobs.append(JobLineV1(job="S3*", status="CANDIDATE", text="; ".join(
            f"{_bare(r.part_id)} ({', '.join(r.evidence)} from {r.counts['producers']}, replies {r.counts['replies']})"
            for r in audit)))
        gaps.append(GapV1(gap_id="gap:s3star-unconfirmed", job="S3*", text=(
            f"no confirmed audit: {len(audit)} part(s) listen to the whole body, none is shown to sample work "
            "and report back")))
    else:
        jobs.append(JobLineV1(job="S3*", status="NO PART FOUND", text="R-census-reader found no quiet census reader"))
        gaps.append(GapV1(gap_id="gap:s3star-none", job="S3*", text="no part is shown to audit the work"))
    jobs.append(JobLineV1(job="S4", status="NO RULE", text="no rule reads the outside or the future"))
    if not wires.read:
        gaps.append(GapV1(gap_id="gap:s4-to-s3", job="S4", text=(
            "nothing on the bus is shown to steer the present by what I see of the outside or the future")))
    else:
        gaps += _s4_s3_gap(atlas, idx, confirmed, wires)
    jobs.append(JobLineV1(job="S5", status="NO RULE", text="no rule; policy lives in files and sign-offs"))
    gaps.append(GapV1(gap_id="gap:s5-unread", job="S5", text=(
        "no running part is shown to set policy from who I am; tiers and allowlists are files and sign-offs")))
    if not wires.read:
        jobs.append(JobLineV1(job="algedonic", status="NO RULE", text="strain is a Redis key, not in the atlas"))
        # GAP_ALGEDONIC_UNSEEN: dig._gap_wire_tells uses this id when wires is omitted from the reading
        gaps.append(GapV1(gap_id=GAP_ALGEDONIC_UNSEEN, job="algedonic", text=(
            "my pain/pleasure line is not in my atlas: strain is a Redis key it does not read")))
    else:
        shown = ", ".join(f"{_bare(b.part_id)} ({len(b.writers)}->{len(b.readers)} in {b.reader_organs} organs)"
                          for b in wires.broadcast[:3])
        jobs.append(JobLineV1(job="algedonic", status="NO RULE", text=(
            f"broadcast keys, pain or news (the rule cannot tell): {shown}" if shown
            else ("no Redis key is read straight by many parts" if keys
                  else "no Redis key is shared by two or more parts in my atlas"))))
        # GAP_ALGEDONIC_NONE: paired with GAP_ALGEDONIC_UNSEEN for dig._gap_wire_tells
        gaps.append(GapV1(gap_id=GAP_ALGEDONIC_NONE, job="algedonic", text=(
            f"no part is shown to be my pain/pleasure line: {len(wires.broadcast)} Redis keys reach many parts "
            "past the bus, and which one carries pain is a claim")))
    jobs.append(JobLineV1(job="metabolism", status="NO RULE", text=(
        "claims only: HTTP calls and shared Redis keys are in the atlas now, so a claim can cite them"
        if wires.read else "claims only: the market and prices are HTTP, not in the atlas")))
    for r in s2:
        o = organ_of.get(r.part_id)
        if o is not None and len(o.members) > 1:
            # One id per matchmaker: two matchmakers in two organs are two facts (not one
            # last-wins collapse). Reminiscence gap-diff keys by gap_id. Live
            # reminiscence_gaps.jsonl did not exist before this PR, so the first live snapshot
            # already carries per-part ids; a "bare id closed / per-part opened" line is only
            # for a scratch dig home that ran an earlier tip of this branch.
            gaps.append(GapV1(gap_id=f"gap:s2-inside-organ:{_bare(r.part_id)}", job="S2", text=(
                f"{_bare(r.part_id)} coordinates from inside organ {o.name or o.organ_id} ({len(o.members)} parts): "
                "jobs do not follow organ lines")))

    kind = {p.part_id: p.kind for p in atlas.parts}
    by_job: dict[str, list[RoleEvidenceV1]] = defaultdict(list)
    for c in confirmed:
        by_job[c.role].append(c)
    for i, j in enumerate(jobs):
        got = by_job.get(j.job)
        if not got:
            continue
        shown = "confirmed by Juniper: " + _names([c.part_id for c in got], 4)
        cands = {r.part_id for r in roles if r.role == j.job and r.strength == "candidate"}
        # Juniper confirming the rule's candidate makes the job CONFIRMED; BY RULE stays BY RULE
        status = "BY RULE" if j.status == "BY RULE" else (
            "CANDIDATE" if j.status == "CANDIDATE" and not cands & {c.part_id for c in got} else "CONFIRMED")
        jobs[i] = JobLineV1(job=j.job, status=status, text=f"{j.text} · {shown}" if status != "CONFIRMED"
                            else f"{shown} · {j.text}")
    gaps = [g for g in gaps if not (g.gap_id in COVERED_BY_CONFIRMATION and any(
        c.role == COVERED_BY_CONFIRMATION[g.gap_id][0]
        and COVERED_BY_CONFIRMATION[g.gap_id][1] in (None, kind.get(c.part_id)) for c in confirmed))]
    if vsm is not None and vsm.s5_shared_with is not None:
        sh = vsm.s5_shared_with
        jobs = [j if j.job != "S5" else JobLineV1(job="S5", status=j.status, text=(
            f"shared with {sh.who} (signs off {', '.join(f.rsplit('/', 1)[-1] for f in sh.signoff_files)}) · "
            f"{j.text}")) for j in jobs]

    mixes: dict[str, OrganMixV1] = {}
    for r in roles + confirmed:
        o = organ_of.get(r.part_id)
        if o is None:
            continue
        mix = mixes.setdefault(o.organ_id, OrganMixV1(organ_id=o.organ_id, name=o.name, size=len(o.members)))
        mix.roles.setdefault(r.role, []).append(r.part_id)

    gaps.sort(key=lambda g: JOBS.index(g.job))
    return CapacityReadingV1(
        atlas_as_of=atlas.as_of, live_parts=len(idx.live), census=idx.census_rows, roles=roles,
        near_misses=servers + collectors, sources=rule_sources(idx), silent_services=silent,
        declared=declared_runner(atlas), jobs=jobs, gaps=gaps,
        organ_mixes=sorted(mixes.values(), key=lambda m: -m.size), confirmed=confirmed,
        s5_shared_with=vsm.s5_shared_with if vsm else None, notes=notes, wires=wires if wires.read else None)


def _s4_s3_gap(atlas: BodyAtlasV1, idx: _Index, held: list[RoleEvidenceV1], wires: WiresV1) -> list[GapV1]:
    """gap:s4-to-s3 from the S4 and S3 parts held by confirmation or a claim that checks (sets
    ``wires.s4_s3``). Empty when some pair links both ways."""
    s4 = [c.part_id for c in held if c.role == "S4"]
    s3 = [c.part_id for c in held if c.role == "S3"]
    found = s4_s3_links(atlas, idx, s4, s3) if s4 and s3 else {}
    wires.s4_s3 = [f"{_bare(a)} -> {_bare(b)}: {', '.join(sorted(v))}" for (a, b), v in sorted(found.items())]
    both = [(a, b) for (a, b) in found if a in s4 and (b, a) in found]
    if not (s4 and s3):
        return [GapV1(gap_id="gap:s4-to-s3", job="S4", text=(
            "I cannot check whether what I see ahead steers what I do now: no part holds S4 and S3 by "
            "Juniper's confirmation or checked evidence, so the two-way link has nothing to check (the atlas "
            "reads bus, HTTP and shared Redis keys)"))]
    if not both:
        return [GapV1(gap_id="gap:s4-to-s3", job="S4", text=(
            "what I see ahead and what I do now do not argue both ways: " + (
                "; ".join(wires.s4_s3[:3]) if found else
                f"no bus, HTTP or Redis link between {_names(s4, 2)} and {_names(s3, 2)}")))]
    return []


def holders(reading: CapacityReadingV1, cap_id: str) -> list[str]:
    """Who a capacity may cite: parts holding its jobs by rule (not a candidate), by Juniper's
    confirmation, or by a claim of Orion's that holds on this read (``reading.claimed``), and for
    cap:s5 Juniper's sign-off files."""
    jobs = CAP_JOBS[cap_id]
    out = [r.part_id for r in reading.roles + reading.confirmed + reading.claimed
           if r.role in jobs and r.strength != "candidate"]
    if cap_id == "cap:s5" and reading.s5_shared_with is not None:
        out += reading.s5_shared_with.signoff_files
    return list(dict.fromkeys(out))


Recheck = Callable[[CapacityClaimV1], EvidenceCheckV1]


def active_claims(claims: list[CapacityClaimV1]) -> dict[tuple[str, str], CapacityClaimV1]:
    """(part, role) -> Orion's standing claim: the latest claim line, unless a later ``withdraw``
    took it back. "Later" is by ``at``, then file order (a merged or hand-edited ledger may be out
    of order)."""
    out: dict[tuple[str, str], CapacityClaimV1] = {}
    for _, c in sorted(enumerate(claims), key=lambda ic: (ic[1].at, ic[0])):
        if c.kind == "claim":
            out[(c.part_id, c.role)] = c
        elif c.kind == "withdraw":
            out.pop((c.part_id, c.role), None)
    return out


def _claim_status(c: CapacityClaimV1, *, live: set[str], confirmed: set, rejected: set, not_s2: set[str],
                  latest: dict, recheck: Recheck | None) -> tuple[str, list[str], list[str]]:
    """A claim's status on this read, what it cites when it holds, and which references failed when
    its evidence does not hold. First failing check wins: Juniper's no, a dead part, Juniper's yes,
    S5 (hers alone), a rule result saying "not this job", a later dispute of Orion's own, then code's
    evidence check (``claims.check_evidence``)."""
    key = (c.part_id, c.role)
    if key in rejected:
        return "rejected", [], []
    if c.part_id not in live:
        return "part not live now", [], []
    if key in confirmed:
        return "confirmed", [], []
    if not CLAIMS_HOLD or c.role == "S5":  # decision 3: code never checks S5 into a role
        return "unconfirmed", [], []
    if c.role == "S2" and c.part_id in not_s2:  # printed as "near misses (not S2)"
        return "rule says no", [], []
    d = latest.get((c.part_id, c.role, "dispute"))
    if d is not None and d.at > c.at:
        return "disputed", [], []
    if recheck is None:
        raise ValueError("attach_ledgers needs recheck (claims.recheck) to read a claim")
    chk = recheck(c)
    return ("evidence-checked", chk.held, []) if chk.holds else ("evidence does not hold", [], chk.failed)


def attach_ledgers(reading: CapacityReadingV1, atlas: BodyAtlasV1, vsm: VsmConfirmedV1 | None,
                   claims: list[CapacityClaimV1], written: list[CapacityV1], *,
                   recheck: Recheck | None = None) -> CapacityReadingV1:
    """Copy of ``reading`` with Orion's claims and capacity sentences read against today's roles.
    The latest claim per (part, role) unless withdrawn, the latest dispute, and the latest line per
    cap id win. ``recheck`` runs code's evidence check on a claim (``claims.recheck``); it is needed
    whenever ``claims`` holds a claim. A claim that passes goes in ``claimed``: a job held by
    nothing stronger prints EVIDENCE-CHECKED, its "no part is shown" gap lines are covered, and a
    capacity may cite the part."""
    out = reading.model_copy(deep=True)
    live = set(claimable(atlas).values())
    confirmed = {(r.part_id, r.role) for r in out.confirmed}
    names = {p.name: p.part_id for p in atlas.parts}
    rejected = {(names.get(c.part, f"part:{c.part}"), c.role) for c in (vsm.rejected if vsm else [])}
    ruled = {(r.part_id, r.role) for r in out.roles}
    held = {(r.part_id, r.role) for r in out.roles + out.confirmed if r.strength != "candidate"}
    not_s2 = {n.part_id for n in out.near_misses}
    latest: dict[tuple[str, str, str], CapacityClaimV1] = {}
    for _, c in sorted(enumerate(claims), key=lambda ic: (ic[1].at, ic[0])):  # by time, as active_claims
        if c.kind == "dispute":
            latest[(c.part_id, c.role, c.kind)] = c
    for k, c in active_claims(claims).items():
        latest[(k[0], k[1], "claim")] = c
    for c in sorted(latest.values(), key=lambda c: c.at):
        key = (c.part_id, c.role)
        failed: list[str] = []
        if c.kind == "dispute":
            status = "rule holds" if key in ruled else "rule gone"
        else:
            status, cites, failed = _claim_status(c, live=live, confirmed=confirmed, rejected=rejected,
                                                  not_s2=not_s2, latest=latest, recheck=recheck)
            if status == "evidence-checked" and key in held:  # a rule gave it since; the rule result holds
                status = "rule gives it"
            elif status == "evidence-checked":
                out.claimed.append(RoleEvidenceV1(part_id=c.part_id, role=c.role, rule="evidence-checked",
                                                  strength="claimed", evidence=cites[:6]))
        out.claims.append(ClaimViewV1(part_id=c.part_id, role=c.role, kind=c.kind, status=status,
                                      because=c.because, at=c.at, failed=failed))
        if status == "rule holds":  # the dispute prints beside the rule result it argues with
            out.jobs = [j if j.job != c.role else j.model_copy(update={"text": f"{j.text} · I dispute "
                        f"{_bare(c.part_id)}"}) for j in out.jobs]
    claimed: dict[str, list[str]] = defaultdict(list)
    for r in out.claimed:
        claimed[r.role].append(r.part_id)
    held_jobs = {role for _, role in held}
    for i, j in enumerate(out.jobs):
        got = claimed.get(j.job)
        if not got:
            continue
        # EVIDENCE-CHECKED only when nothing stronger holds the job; a rule or Juniper's yes outranks it.
        # The job line names every claim that holds (the claims line below does not repeat them).
        shown = f"my claim: {_names(got, 4)}"
        out.jobs[i] = (j.model_copy(update={"text": f"{j.text} · {shown}"}) if j.job in held_jobs
                       else JobLineV1(job=j.job, status="EVIDENCE-CHECKED", text=f"{shown} · {j.text}"))
    # 2026-11-04 (supersedes #3107's "a claim never clears a gap line"): a claim code's evidence check
    # passes covers the "no part is shown" gap lines a confirmation covers (gap:s5-unread wants a
    # service). Atlas-blind gaps stay. The S4 -> S3 link is checked with the claimed parts too.
    kind = {p.part_id: p.kind for p in atlas.parts}
    out.gaps = [g for g in out.gaps if not (g.gap_id in COVERED_BY_CONFIRMATION and any(
        r.role == COVERED_BY_CONFIRMATION[g.gap_id][0]
        and COVERED_BY_CONFIRMATION[g.gap_id][1] in (None, kind.get(r.part_id)) for r in out.claimed))]
    if out.wires is not None and any(r.role in ("S3", "S4") for r in out.claimed):
        out.gaps = [g for g in out.gaps if g.gap_id != "gap:s4-to-s3"]
        out.gaps += _s4_s3_gap(atlas, _Index(atlas), out.confirmed + out.claimed, out.wires)
        out.gaps.sort(key=lambda g: JOBS.index(g.job))
    organ_of = {m: o for o in atlas.organs for m in o.members}
    mixes = {m.organ_id: m for m in out.organ_mixes}
    for r in out.claimed:
        o = organ_of.get(r.part_id)
        if o is not None:
            mix = mixes.setdefault(o.organ_id, OrganMixV1(organ_id=o.organ_id, name=o.name, size=len(o.members)))
            got = mix.roles.setdefault(r.role, [])
            if r.part_id not in got:  # a claim on the rule's own candidate is already listed
                got.append(r.part_id)
    out.organ_mixes = sorted(mixes.values(), key=lambda m: -m.size)
    last: dict[str, CapacityV1] = {}
    for w in written:
        last[w.cap_id] = w
    for cap_id in CAP_JOBS:
        hs = holders(out, cap_id)
        held_names = {_bare(h) for h in hs}
        w = last.get(cap_id)
        jobs = "/".join(CAP_JOBS[cap_id])
        if w is not None:
            gone = [c for c in w.cites if c not in held_names]
            if gone:
                out.capacities.append(CapacityViewV1(cap_id=cap_id, status="stale", holders=hs, sentence=w.sentence,
                                                     text=f'STALE ({", ".join(gone)} no longer holds {jobs}): "{w.sentence}"'))
            else:
                out.capacities.append(CapacityViewV1(cap_id=cap_id, status="written", holders=hs, sentence=w.sentence,
                                                     text=f'"{w.sentence}"'))
        elif hs:
            out.capacities.append(CapacityViewV1(cap_id=cap_id, status="not written", holders=hs,
                                                 text="not written yet; may cite " + _names(hs, 4)))
        else:
            out.capacities.append(CapacityViewV1(cap_id=cap_id, status="gap", holders=[], text=(
                f"I cannot yet say: no part holds {jobs} by rule, confirmation or checked claim")))
    return out


def open_jobs(reading: CapacityReadingV1) -> list[tuple[Job, list[str]]]:
    """The jobs Orion should claim now: no part holds them by rule, by Juniper's confirmation or by
    a claim that holds on this read, and (with ``CLAIMS_HOLD`` off) no claim waits on Juniper. Each
    comes with the parts a rule found as candidates for it that Orion has not claimed for it yet
    (a rejected one stays out). Read with ``reading.claims`` attached (``attach_ledgers``).
    S5 is left out while it is shared with Juniper (decision 3, ``s5_shared_with``): Orion may
    still claim a part for it, but is never told to (turn 00655f13 declined to, on purpose)."""
    held = {r.role for r in reading.roles + reading.confirmed + reading.claimed if r.strength != "candidate"}
    if reading.s5_shared_with is not None:
        held.add("S5")
    # a waiting (S5) or failing claim is on its own to-do line, not offered again
    waiting = {c.role for c in reading.claims
               if c.kind == "claim" and c.status in ("unconfirmed", "evidence does not hold")}
    tried = {(c.part_id, c.role) for c in reading.claims if c.kind == "claim"}
    out: list[tuple[Job, list[str]]] = []
    for job in JOBS:
        if job in held or job in waiting:
            continue
        cands = [r.part_id for r in reading.roles
                 if r.role == job and r.strength == "candidate" and (r.part_id, job) not in tried]
        out.append((job, list(dict.fromkeys(cands))))
    return out


def failed_claims(reading: CapacityReadingV1) -> list[ClaimViewV1]:
    """Orion's claims whose evidence does not hold on this read (each names the reference that
    failed): Orion fixes or withdraws each, oldest first. Listed even when another part holds the
    job: a false claim should not stand in the ledger unnoticed."""
    return sorted((c for c in reading.claims if c.kind == "claim" and c.status == "evidence does not hold"),
                  key=lambda c: c.at)


def pending_claims(reading: CapacityReadingV1) -> list[ClaimViewV1]:
    """Claims waiting for Juniper's yes or no: S5 (code never checks it), or all with CLAIMS_HOLD off."""
    return sorted((c for c in reading.claims if c.kind == "claim" and c.status == "unconfirmed"), key=lambda c: c.at)


def vetoable_claims(reading: CapacityReadingV1) -> list[ClaimViewV1]:
    """Claims that hold by code's check; Juniper may veto any (her rejection wins), but need not answer."""
    return sorted((c for c in reading.claims if c.status == "evidence-checked"), key=lambda c: c.at)


def hits(reading: CapacityReadingV1, rule: str) -> set[str]:
    return {r.part_id for r in reading.roles if r.rule == rule}


# Who stands behind a status, printed under the job lines. Orion read "BY RULE" as "confirmed" (turn
# 1ee0e35d, 2026-11-04) while Juniper had confirmed nothing. The eval's size budget leaves room for
# these three only; the other statuses (CANDIDATE, NO RULE, NO PART FOUND) say no one holds the job.
STATUS_MEANINGS = {
    "BY RULE": "a rule, not Juniper",
    "CONFIRMED": "Juniper",
    "EVIDENCE-CHECKED": "code, not Juniper",
}
# a claim that holds prints on its job line; these are the ones that hold nothing, and why
CLAIM_LINES = ("unconfirmed", "evidence does not hold", "rule says no", "disputed", "rule gives it", "rejected",
               "part not live now")


def render(reading: CapacityReadingV1) -> list[str]:
    """The printout (the caller caps it and adds the file path)."""
    lines = [f"capacities (VSM lens) · body atlas {reading.atlas_as_of[:16]}Z · {reading.live_parts} live "
             f"services/endpoints · rules {reading.rules_version}"]
    for j in reading.jobs:
        label = f"{j.job} {JOB_TITLES[j.job]}"
        lines.append(f"{label:<21} {j.status:<13} {j.text}")
    shown = {j.status for j in reading.jobs}
    legend = [f"{s} = {m}" for s, m in STATUS_MEANINGS.items() if s in shown]
    if legend:
        lines.append("status: " + " · ".join(legend))
    servers = sorted({_bare(n.part_id) for n in reading.near_misses if n.rule == "R-server"})
    collectors = sorted({_bare(n.part_id) for n in reading.near_misses if n.rule == "R-collector"})
    lines.append("near misses (not S2): servers " + (", ".join(servers) or "none")
                 + " · collectors " + (", ".join(collectors) or "none"))
    lines.append(f"input candidates (world or clock; the rule cannot tell): {len(reading.sources)}")
    census = [c for c in reading.census if c.census]
    lines.append("census: " + (", ".join(f"{c.channel} {c.share:.0%}" for c in census) or "none"))
    w = reading.wires
    if w is not None:
        lines.append(f"past the bus: {w.calls} HTTP calls to {w.callees} parts · {w.keys} shared Redis keys "
                     f"({w.private_keys} private; {w.dynamic_services} services build keys I cannot read exactly, "
                     "beyond code most services share)")
    lines += [f"declared: {d}" for d in reading.declared]
    disputes = [c for c in reading.claims if c.kind == "dispute"]
    by_status: dict[str, list[str]] = defaultdict(list)
    for c in reading.claims:
        if c.kind == "claim":
            by_status[c.status].append(f"{_bare(c.part_id)} {c.role}")
    # disputes print below, one "I dispute" line each (+N more): no separate count (size budget)
    lines.append(f"my claims: {sum(len(v) for v in by_status.values())} ({len(by_status['evidence-checked'])} "
                 f"evidence-checked, {len(by_status['confirmed'])} confirmed by Juniper)")
    for status in CLAIM_LINES:
        if by_status[status]:
            # "unconfirmed" is S5 (Juniper's to answer; the dig tail asks her) or CLAIMS_HOLD off
            lines.append(f"  {status}: " + _names(by_status[status], 6))
    for d in disputes[:3]:
        lines.append(f"  I dispute {_bare(d.part_id)} {d.role} ({d.status}): {d.because[:40]}")
    if len(disputes) > 3:
        lines.append(f"  +{len(disputes) - 3} more disputes in the file")
    lines += [f"note: {n[:90]}" for n in reading.notes[:3]]
    if reading.capacities:
        lines.append("capacities (my words; cite only job holders):")
        lines += [f"  {c.cap_id:<14} {c.text}" for c in reading.capacities]
    lines.append(f"gaps: {len(reading.gaps)} (python -P -m orion.dig capacities gaps)")
    return lines


def render_gaps(reading: CapacityReadingV1) -> list[str]:
    lines = [f"{len(reading.gaps)} gaps: what my atlas does not show any part doing (written by code from "
             f"the atlas of {reading.atlas_as_of[:16]}Z, rules {reading.rules_version}; I cannot remove them):"]
    lines += [f"- {g.job}: {g.text}" for g in reading.gaps]
    return lines
