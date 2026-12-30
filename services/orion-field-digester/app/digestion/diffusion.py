from __future__ import annotations

from orion.schemas.field_state import FieldStateV1


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def apply_diffusion(state: FieldStateV1, *, diffusion_rate: float) -> None:
    """Recompute every diffused capability channel fresh from this tick's node/
    capability state (2026-07-12 fix -- see
    docs/notes/2026-07-12-metrics-swamp-arsonist-review.md and the redesign
    plan's Phase 1 for the double-counting bug this is related to but
    distinct from).

    Previously this accumulated across ticks (`tgt[ch] = min(1.0, tgt.get(ch,
    0.0) + contribution)`), carrying forward whatever was already there. With
    `BIOMETRICS_FIELD_DECAY_RATE=0.92` (8% removed per tick) and multiple real
    edges/channels routinely contributing up to `weight * diffusion_rate`
    (commonly ~0.9) each tick, the additive carryover overwhelmed decay almost
    immediately and pinned capability channels like `capability:orchestration`'s
    "pressure" at exactly 1.0 permanently, regardless of current real load --
    confirmed live: `resource_pressure` had been dead-flat 1.0 for the entire
    observed history, including before this fix, unrelated to any actual
    hardware/transport state.

    Root cause was two compounding issues, both fixed here:
    1. Multiple source channels legitimately feed the same target channel by
       design (e.g. node:athena->capability:orchestration maps BOTH
       execution_friction AND failure_pressure onto "reliability_pressure" --
       orchestration capability is meant to reflect either stressor). These were SUMMED
       into the target, even within a single tick, rather than combined via
       max() -- two moderately-stressed channels alone could push a target
       near ceiling in one tick. Now: whichever contributing channel is
       currently worse dominates that tick's reading for the shared target,
       matching the same principle already used everywhere else in this
       redesign (self-state's own channel merging, the Phase 1 double-count
       fix).
    2. The result then carried forward and accumulated further next tick.
       Now: fully memoryless per diffusion-target channel. Each tick
       recomputes every such channel from scratch from the current
       node_vectors/capability_vectors, the same way orion-self-state-
       runtime's build_self_state() is already memoryless. A capability's
       pressure now reflects current load, not an ever-ratcheting historical
       maximum. Channels nothing measured this tick are DROPPED (key and
       provenance, 2026-10-07; until then they were zeroed, which read as a
       measured calm) -- but only the specific channels that are
       ever a diffusion target for that capability; everything else in the
       dict (e.g. a confidence/available_capacity baseline the caller already
       reconciled in) is left untouched, so a capability with no incoming
       "pressure" edge at all still keeps its sensible 1.0 defaults instead
       of losing the key entirely.

    capability_provenance (Phase 3) is updated to match: previously it
    already tracked "which edge source contributed the most THIS tick" (a
    memoryless computation) while the actual persisted VALUE was a multi-tick
    accumulated blend from whichever past ticks contributed -- an internal
    inconsistency (provenance and the score it was explaining described two
    different things). Both are now memoryless together, so provenance and
    score are always consistent: provenance names the source that actually
    produced the score displayed this tick, and is dropped together with the
    value when nobody measured the channel.

    Precedence between direct diffusion and the pressure-derived formula
    (2026-07-12 follow-up): a capability can have BOTH a direct diffusion edge
    into "confidence"/"available_capacity" (capability:transport did, via
    delivery_confidence/stream_backlog_health, until those were retired
    2026-09-25) AND a "pressure" target, whose derived formula below would otherwise
    unconditionally overwrite them. Direct diffusion wins when it actually
    contributed a real (>0) value THIS tick (checked via best_source, not via
    static channel-map membership -- a capability can be configured with a
    direct confidence/available_capacity edge yet receive nothing from it in
    a given tick, e.g. its source is temporarily missing that field; in that
    case the derived formula must still run as a fallback instead of leaving
    the channel hard-floored at 0.0). Every other capability (no direct edge
    into either channel) is unaffected. This was previously masked because
    the then-live stream_backlog_pressure was idle (0.0) in observed traffic,
    making both formulas agree by coincidence.
    """
    best_contribution: dict[tuple[str, str], float] = {}
    best_source: dict[tuple[str, str], str] = {}
    # Attribution for channels whose source measured exactly 0.0. Kept apart
    # from best_source because that dict doubles as the derived-fallback gate
    # below; this one only ever reaches capability_provenance.
    measured_zero_source: dict[tuple[str, str], str] = {}
    possible_targets: dict[str, set[str]] = {}

    # Every (capability, channel) diffusion writes -- see the cap->cap source
    # check in the loop below.
    diffused_channels = {(e.target_id, tgt_ch) for e in state.edges for tgt_ch in e.channel_map.values()}

    for edge in state.edges:
        src = state.node_vectors.get(edge.source_id) or state.capability_vectors.get(edge.source_id, {})
        for src_ch, tgt_ch in edge.channel_map.items():
            possible_targets.setdefault(edge.target_id, set()).add(tgt_ch)
            # `src_ch in src` separates two cases the old `.get(src_ch, 0.0)`
            # could not: the source has no value for this channel this tick
            # (genuinely unknown), versus the source measured exactly 0.0
            # (known, and healthy). Both produced a 0.0 contribution, and only
            # the first should stay anonymous.
            src_measured = src_ch in src
            if (edge.source_id, src_ch) in diffused_channels:
                # A capability source channel that diffusion itself produces is
                # re-seeded by reconcile every tick (0.0) even when diffusion
                # dropped it as unmeasured, so key presence proves nothing.
                # Its provenance is not re-seeded: measured means diffusion
                # attributed it (on the tick that produced the value read here).
                src_measured = src_ch in state.capability_provenance.get(edge.source_id, {})
            src_val = float(src.get(src_ch, 0.0)) if src_measured else 0.0
            contribution = _clamp01(src_val * edge.weight * diffusion_rate)
            key = (edge.target_id, tgt_ch)
            # Only a real (>0) contribution may win the max -- a zero must not
            # overwrite another edge's real one just by being evaluated later
            # in iteration order.
            if contribution > 0.0 and contribution >= best_contribution.get(key, 0.0):
                best_contribution[key] = contribution
                best_source[key] = edge.source_id
            elif src_measured:
                # A measured zero is attribution ONLY, tracked separately from
                # best_source on purpose. best_source is also the gate for the
                # derived confidence/available_capacity fallback below, and
                # putting a measured zero into it would skip that fallback and
                # hard-floor those channels to 0.0 -- the exact failure the
                # gate's own comment warns about.
                #
                # Without recording it somewhere, though, a capability whose
                # source is genuinely healthy is byte-for-byte identical to one
                # never measured at all: pressure 0.0, provenance {}, and
                # confidence/available_capacity fabricated back to 1.0. That is
                # the "schema-valid payload with meaningless content"
                # CLAUDE.md 0A bans, and it is what made capability:vision's
                # real edge (PR #1616) indistinguishable at rest from the
                # fabricated vector it was built to replace.
                measured_zero_source.setdefault(key, edge.source_id)

    for target_id, channels in possible_targets.items():
        tgt = state.capability_vectors.setdefault(target_id, {})
        provenance = state.capability_provenance.setdefault(target_id, {})
        for tgt_ch in channels:
            key = (target_id, tgt_ch)
            attributed = best_source.get(key) or measured_zero_source.get(key)
            if attributed is not None:
                tgt[tgt_ch] = best_contribution.get(key, 0.0)
                provenance[tgt_ch] = attributed
            else:
                # Nobody measured this channel this tick: no edge source carries
                # it (every EXPIRING_NODE_CHANNELS input expired, or the source
                # node never reported). DROP the key -- value and provenance
                # together -- instead of writing 0.0 (2026-10-07,
                # fix/field-capability-unmeasured-fallback). A 0.0 here read as
                # "measured calm" to every generic consumer; reconcile re-seeds
                # the default each tick, so the drop must happen here, the last
                # writer before the tick is saved. Same convention one layer up
                # from decay.py's expire_unrefreshed_channels(): an absent key
                # means unmeasured.
                tgt.pop(tgt_ch, None)
                provenance.pop(tgt_ch, None)

        if "pressure" not in channels:
            # No edge targets this capability's pressure at all, so nothing
            # measures it: reconcile's seeded 0.0 must not survive as a calm
            # reading, and the derived channels below must not be computed
            # from it (2026-11: capability:transport after its only pressure
            # source, node:substrate.bus_synaptic, was retired -- PE suite
            # rebuild step 5).
            tgt.pop("pressure", None)
            provenance.pop("pressure", None)
        # Per derived channel, the skip below gates on best_source (a real
        # >0 contribution THIS tick), not on whether a direct edge is
        # merely configured -- a capability can have
        # "available_capacity"/"confidence" as configured targets yet
        # receive no contribution some tick (e.g. its source is
        # temporarily missing that field), in which case the derived
        # fallback must still run instead of leaving the channel
        # hard-floored at 0.0.
        #
        # The derived formula needs a MEASURED pressure. With pressure
        # unmeasured (dropped above) it used to compute 1 - 0 = 1.0 --
        # an unmeasured capability reading perfectly confident with full
        # capacity. Now those derived channels are dropped too.
        pressure_measured = "pressure" in tgt
        for derived_ch, derive in (
            ("available_capacity", lambda p: max(0.0, 1.0 - p)),
            ("confidence", lambda p: max(0.0, 1.0 - 0.5 * p)),
        ):
            if (target_id, derived_ch) in best_source:
                continue  # direct diffusion contributed for real this tick
            if pressure_measured:
                tgt[derived_ch] = derive(tgt["pressure"])
                # Derived from pressure, not from any direct edge that
                # measured exactly 0 -- do not leave that edge named.
                provenance.pop(derived_ch, None)
            elif (target_id, derived_ch) in measured_zero_source:
                pass  # a direct edge really measured 0.0: keep it
            else:
                tgt.pop(derived_ch, None)
                provenance.pop(derived_ch, None)
