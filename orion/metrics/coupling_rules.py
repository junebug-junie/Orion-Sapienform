"""What the two hourly coupling numbers count: the rules, and the definition built from them.

The producer computes with these values (orion/substrate/whole_body_structure*.py and
causal_geometry_channels.py import them) and ``orion.metrics.lineage`` puts the text below in the
metric lock. So changing a value here changes the recorded definition, and
scripts/check_definition_drift.py reports it (issue #5681). Here and not in orion/substrate,
because the static gates run without numpy.

A change that is not one of these values does not show by itself: another formula, another null, another
query or bus pooling rule. Edit the text in ``coupling_definitions`` in the same commit.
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
# The body block draws its shifted copies from every row with body surprise, as the replay's
# 30-day body-only block did (copies ~19 h apart for 16 channels). A 7-day span would put them
# ~4.6 h apart, raise the chance level and read real body structure as chance (review finding).
LOAD_DAYS = 30
# Live-only rule: a channel must be present in 75% of the scored 24 h window. The span rule (90%)
# is the replay's; this one only stops an outage of 6 h or more in the last day from reading as
# "decoupled". It is looser than 90% because the bus mirror marks some buckets partial every day
# (28 of 288 on 2026-12-09, which put every bus channel at 89.6%).
WINDOW_MIN_PRESENCE = 0.75
LEVEL_CHANNELS = ("world:cooling_watts",)

BODY_CHANNEL_PREFIX = "body:"  # athena's readings, named so by the loader
BODY_BUS_PREFIX = "orion:biometrics"
# Bus channels whose payload orion-biometrics computes from body sensors alone, so they are body,
# not mind, though their names do not start with "orion:biometrics" (Orion's review of PR #4846):
# - orion:telemetry:biometrics: TELEMETRY_PUBLISH_CHANNEL, services/orion-biometrics/app/settings.py
# - orion:spark:signal: SPARK_SIGNAL_CHANNEL; intensity = the cluster "strain" composite,
#   services/orion-biometrics/app/main.py (the SparkSignalV1 after the cluster publish). Only half
#   of it: see TWO_SIDED_BUS_CHANNELS.
# Live 12-09, filing them as mind put one organ on both sides of body-mind coupling.
BIOMETRICS_DERIVED_BUS_CHANNELS = frozenset({"orion:telemetry:biometrics", "orion:spark:signal"})

# Channels (as loaded, with the bus: prefix) that body-mind coupling leaves out, because each carries
# both body and mind messages. Juniper's choices, 2026-12-22. Layer 1 keeps them.
# - orion:spark:signal (issue #5650): orion-equilibrium-service sends 5,736 of its 11,475 messages a
#   day and also sends orion:equilibrium:snapshot, so its own clock read as body and mind together.
# - orion:signals:* (issue #5674): orion-signal-gateway's copies of other traffic, counted as one
#   channel. 90% camera, 0.9% orion-biometrics (49,657 signals in a 240,000-message bus sample over
#   24 h). It was filed as mind, and any step in it moves the number until the 14-day profile catches up.
# orion:grammar:event stays in as mind, though orion-biometrics sends 56% of it: leaving it out made no
# clear difference (median z 2.80 without, 2.52 with, one seed, inside the draw noise; issue #5674).
TWO_SIDED_BUS_CHANNELS = frozenset({"bus:orion:spark:signal", "bus:orion:signals:*"})

# Tables the loader counts rows of, and the side each is on. The loader takes the side from here.
COUNT_SOURCES = {
    "attention_salience_trace": "mind",
    "grammar_acts": "mind",
    "cockpit_turn_sighting": "mind",
    "curiosity_run_outcomes": "mind",
    "chat_message(user)": "world",
    "vision_events": "world",
    "hub_attention_minute": "world",
}


def coupling_definitions() -> dict[str, str]:
    """StructureFeatureV1 field of WholeBodyStructureV1 -> what it measures, in words."""
    surprise = (
        "Input: 5-minute surprise of athena's readings and the mesh's counts (bus counts as log1p; bus buckets the "
        f"mirror marked partial are missing), each value minus its own UTC hour-of-day mean over the previous {PROFILE_DAYS} "
        f"days (at least {PROFILE_MIN_DAYS}). Window: the last {WINDOW_BUCKETS} buckets. A channel counts when it is not "
        f"constant and its surprise is present in {MIN_PRESENCE:.0%} of the span and {WINDOW_MIN_PRESENCE:.0%} of the "
        f"window. Copies with |r| >= {COPY_THRESHOLD} are merged. Correlations are shrunk by {SHRINKAGE}. Compared with "
        f"{N_NULL} copies in which every channel is shifted in time."
    )
    return {
        "body_coupling": (
            f"How much the body pressures move together: Gaussian total correlation in nats of the {BODY_CHANNEL_PREFIX}* channels. "
            f"Span: from the first body surprise in the last {LOAD_DAYS} days to the window end. {surprise}"
        ),
        "body_mind_coupling": (
            "How much the body group and the mind group move together: Gaussian mutual information in nats. "
            f"Body: {BODY_CHANNEL_PREFIX}* channels, bus channels starting with {BODY_BUS_PREFIX}, and "
            f"{', '.join(sorted(BIOMETRICS_DERIVED_BUS_CHANNELS))}, except those left out below. Mind: every other bus "
            f"channel, and the rows of {', '.join(k for k, side in COUNT_SOURCES.items() if side == 'mind')}. Names the bus catalog pools, such as orion:vision:reply:*, count as one "
            f"channel. World channels ({', '.join(k for k, side in COUNT_SOURCES.items() if side == 'world')}, "
            f"{', '.join(LEVEL_CHANNELS)}) are on neither side, but they enter the copy merge and the shifted copies. vision_events of the body car's own view are not read at all. A merged "
            "copy takes the group of its alphabetically first member. "
            f"Left out, because they carry both body and mind messages: {', '.join(sorted(TWO_SIDED_BUS_CHANNELS))}. "
            f"A count channel must be nonzero in {MIN_PRESENCE:.0%} of its covered buckets; {BODY_CHANNEL_PREFIX}* and "
            f"{', '.join(LEVEL_CHANNELS)} are levels and need not. Span: {SPAN_DAYS} days. {surprise}"
        ),
    }
