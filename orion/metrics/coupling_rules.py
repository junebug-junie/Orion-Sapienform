"""What the two hourly coupling numbers count: the rules, and the definition built from them.

The producer computes with these values (orion/substrate/whole_body_structure*.py and
causal_geometry_channels.py import them) and ``orion.metrics.lineage`` puts the text below in the
metric lock. So changing a value here changes the recorded definition, and
scripts/check_definition_drift.py reports it (issue #5681). Here and not in orion/substrate,
because the static gates run without numpy.

A change of method that is not one of these values (another formula, another null) does not show by
itself: edit the text in ``coupling_definitions`` in the same commit.
"""
from __future__ import annotations

BUCKETS_PER_DAY = 288  # 5-minute buckets
PROFILE_DAYS = 14
PROFILE_MIN_DAYS = 3
MIN_PRESENCE = 0.9
SHRINKAGE = 0.1
COPY_THRESHOLD = 0.95
WINDOW_BUCKETS = BUCKETS_PER_DAY  # 24 h of 5-minute buckets
SPAN_DAYS = 7  # channel rule and shifted null draw from the last 7 days of surprise
N_NULL = 20  # same as the Patch 2 replay
# Live-only rule: a channel must be present in 75% of the scored 24 h window. The span rule (90%)
# is the replay's; this one only stops an outage of 6 h or more in the last day from reading as
# "decoupled". It is looser than 90% because the bus mirror marks some buckets partial every day
# (28 of 288 on 2026-12-09, which put every bus channel at 89.6%).
WINDOW_MIN_PRESENCE = 0.75
LEVEL_CHANNELS = ("world:cooling_watts",)

BODY_BUS_PREFIX = "orion:biometrics"
# Bus channels whose payload orion-biometrics computes from body sensors alone, so they are body,
# not mind, though their names do not start with "orion:biometrics" (Orion's review of PR #4846):
# - orion:telemetry:biometrics: TELEMETRY_PUBLISH_CHANNEL, services/orion-biometrics/app/settings.py
# - orion:spark:signal: SPARK_SIGNAL_CHANNEL; intensity = the cluster "strain" composite,
#   services/orion-biometrics/app/main.py (the SparkSignalV1 after the cluster publish). Only half
#   of it: see TWO_SIDED_BUS_CHANNELS.
# Live 12-09, filing them as mind put one organ on both sides of body-mind coupling.
BIOMETRICS_DERIVED_BUS_CHANNELS = frozenset({"orion:telemetry:biometrics", "orion:spark:signal"})

# Channels (as loaded, with the bus: prefix) that body-mind coupling leaves out, because a body
# service and a mind service both send them. orion-equilibrium-service sends 5,736 of the 11,475
# orion:spark:signal messages a day and also sends orion:equilibrium:snapshot, so its own clock read
# as body and mind moving together (issue #5650, Juniper's choice 2026-12-22). Layer 1 keeps them.
TWO_SIDED_BUS_CHANNELS = frozenset({"bus:orion:spark:signal"})


def coupling_definitions() -> dict[str, str]:
    """StructureFeatureV1 field of WholeBodyStructureV1 -> what it measures, in words."""
    surprise = (
        f"Input: 5-minute surprise, each value minus its own hour-of-day mean over the previous {PROFILE_DAYS} days "
        f"(at least {PROFILE_MIN_DAYS}). Window: the last {WINDOW_BUCKETS} buckets. A channel counts when present in "
        f"{MIN_PRESENCE:.0%} of the span and {WINDOW_MIN_PRESENCE:.0%} of the window. Copies with |r| >= "
        f"{COPY_THRESHOLD} are merged. Correlations are shrunk by {SHRINKAGE}. Compared with {N_NULL} time-shifted copies."
    )
    return {
        "body_coupling": (
            "How much the body pressures move together: Gaussian total correlation in nats of the body:* channels. "
            f"Span: every row with body surprise. {surprise}"
        ),
        "body_mind_coupling": (
            "How much the body group and the mind group move together: Gaussian mutual information in nats. "
            f"Body: body:* channels, bus channels starting with {BODY_BUS_PREFIX}, and "
            f"{', '.join(sorted(BIOMETRICS_DERIVED_BUS_CHANNELS))}. Mind: every other bus channel (orion:signals:* is "
            "counted as one channel) and the cognition counts. "
            f"Left out, because a body and a mind service both send them: {', '.join(sorted(TWO_SIDED_BUS_CHANNELS))}. "
            f"A count channel must be nonzero in {MIN_PRESENCE:.0%} of its buckets; levels ({', '.join(LEVEL_CHANNELS)}) "
            f"need not. Span: {SPAN_DAYS} days. {surprise}"
        ),
    }
