# Metrics

Read this before you add, change, judge or retire a metric or signal.

## Metric quality gate

Every time a new metric, signal, or telemetry channel gets wired into a pipeline, model, or cognition loop, it must clear this gate and the static CI gate before further work builds on top of it. This is not a one-time judgment call — re-run it every time, even for a metric that "seems obviously fine." Sunk cost in a build is not a reason to skip it.

Required, in order, before wiring a metric in:

1. **Trace provenance to real code.** Where does this value actually come from? Point to the producing function/line, not a schema comment or an assumption. If you cannot trace it, you do not understand it yet.
2. **Independence check.** Name the causal chain connecting this metric to every metric already in the same model. If the chain is short and direct (same sensor, same upstream computation, a monotonic transform of something already included), it is not independent — flag it as redundant, not as new signal.
3. **Theory anchor, not vibes.** State the specific, named justification for why this metric measures what it claims to measure. "Seems related" is not an anchor. If there is no real theory, do not build a detector for it yet — say so and stop.
4. **Live-data sanity check.** Pull real data and look at it. Confirm it is not degenerate (flat, always-null, always-saturated) before treating it as usable signal. Config existing or code compiling is not evidence. This is not just "does it vary" — check whether it can ever return to a genuine rest/calm state, not merely whether the numbers move. A metric can vary continuously and still be structurally incapable of reading "calm": `bus_synaptic_prediction_error()` (2026-07-26) varied in real time yet had a mathematically permanent ~0.27 floor (`mean(|z|)` for a calm z-score population has expected value `sqrt(2/pi)`, not 0) — caught only by recovering the underlying pre-aggregation statistic from the already-stored value and checking its theoretical rest point by hand, not by eyeballing the aggregate's variance. Conversely, a metric reading a suspiciously clean 0.0 is not automatically "confirmed calm" either — `node:substrate.route`'s `prediction_error` (same day) went subnormal and was heading to exact 0.0 because a generic staleness-decay loop (`services/orion-field-digester/app/digestion/decay.py`'s `NODE_DECAY_CHANNELS`) was silently multiplying it by 0.92 every tick for 48+ hours since nothing ever refreshed it — a *decayed-to-zero* artifact that looked identical to *genuinely-calm-at-zero* until the raw history was pulled and the exact geometric ratio between successive values was checked by hand. Both directions of this failure were only found by recovering the real numbers from what was already persisted, not by re-deriving from code alone.
5. **Existing-mechanism check.** Search the repo for whether this already exists before building it new.
6. **Reversibility.** If this metric turns out wrong after more is built on it, is it cheap to remove, or does it get baked into a schema/manifest/training default that is expensive to unwind?

A metric that fails 1-4 does not get wired in. Record the findings from this gate in the same design doc or PR description as the metric itself — do not pass it verbally and move on.

**When a metric is replaced by a better one, retire the old one completely — do not leave a partial exclusion in place.** A narrow, known-bad instrument that is merely excluded from one consumer (e.g. left out of an aggregate's active-domain set) but still ticking, still writing its node, and still readable by every *other* consumer that iterates generically is not retired, it is hiding. Confirmed live 2026-07-26: `transport_prediction_error()` was excluded from `attention_self_model.py`'s `ACTIVE_INFERENCE_DOMAINS` (known dead, narrow 2-Redis-Stream census literally named `orion:stream:world_pulse:*` in config — not real inter-service bus traffic) yet its tick kept running and its node kept winning real budget slots in `orion/substrate/endogenous_curiosity.py`, a live, generic, autonomy-adjacent consumer nobody had checked. When a real successor exists, kill the old tick/producer outright — the same "kill means kill, no fallback to the thing being killed" principle that already applies to retiring a dependency applies here to retiring a metric — do not settle for "we stopped citing it in the new formula."

## Before you call a metric dead, stuck or calm

Trace it first. Start at `config/field/field_channel_glossary.v1.yaml`, then run `python3 scripts/check_metric_lineage.py --metric <name>`.

- **Pinned at zero is an unfiled bug.** So is pinned at the maximum. Count distinct values before you believe either.
- **Silence is not calm.** A statistic that updates on events freezes when events stop.
- **A missing reading has no cause.** Say "no reading". Do not say why unless something recorded why.
- **A short window lies.** Do not report a minimum, maximum or distinct count from a few minutes.
- **Name the comparison.** Something that moved after your change may have moved anyway.
- **A cooldown caps a rate,** so a capped rate cannot show how bad things are.
- **Judge attention by rate, not by count.** Use wins when eligible, and eligibility against the source's own events.
- **athena winning most attention ticks is expected.** It is how the mesh is built.

## Changing a metric that something reads

Find the readers first. If the meaning or threshold would change for one of them, stop and ask Juniper: change it, or add one beside it. When your branch changes a definition, regenerate the lock file with `scripts/check_definition_drift.py --update`.

## Comparing models

Report the size of the effect and the uncertainty. A lower average alone does not promote a model. Juniper's own rules stay in as starting beliefs; see [juniper.md](juniper.md).
