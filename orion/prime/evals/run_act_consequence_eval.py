"""Eval: act-consequence Patches 3 and 4 stay off, and the on path names readers.

Runs the frame, hunger, seed, ranking and Goodhart fixtures. Exit 1 on any failed check.
Live proof (a Prime thought cites an action_outcome) cannot run while the switch is off.

Run: ``PYTHONPATH=. python orion/prime/evals/run_act_consequence_eval.py``
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

from orion.act_consequence import (
    ACT_CONSEQUENCE_READERS_LIVE,
    action_outcome_seed,
    apply_magnitude_rules,
    goodhart_roundup_line,
    track_record_line,
    use_drop_needs,
)
from orion.prime.hunger import compute_needs, is_held_output_used_act
from orion.prime.state import PrimeStateV1
from orion.prime.thought import FrameInputs, build_frame
from orion.temporal_self.now import parse_organs

import yaml

T = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
REPO = Path(__file__).resolve().parents[3]


def _check(name: str, ok: bool, failed: list[str]) -> None:
    print(("PASS" if ok else "FAIL"), name)
    if not ok:
        failed.append(name)


def main() -> int:
    failed: list[str] = []
    _check("switch defaults off", ACT_CONSEQUENCE_READERS_LIVE is False, failed)

    frame = build_frame(PrimeStateV1(), FrameInputs(now=T, attention_schema="attention: quiet"))
    _check("off: frame has no track-record line", "HOW MY ACTS HAVE GONE" not in frame, failed)

    used = {"dispatch_kind": "act:look", "target_id": "hub.retro_watch", "signal_id": "output_used"}
    _check("off: hunger holds output_used", is_held_output_used_act("action_outcome", used) is True, failed)

    needs = compute_needs(PrimeStateV1(), T, {"surprises": [], "use_drops": [{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 4}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 40}},
        "citing": {"reverie": 10, "curiosity": 8, "dream": 7},
    }]})
    _check("off: use-drop need absent", all("painting" not in n.content for n in needs), failed)

    seed = action_outcome_seed({"event_id": "action_outcome:9",
                                "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
                                "claim_upheld": False}, live=False)
    _check("off: self-inquiry seed absent", seed is None, failed)

    organs_doc = yaml.safe_load((REPO / "config/integration/organs.yaml").read_text())
    _check("yaml lists action_outcome surprise_nats",
           organs_doc["organs"]["prediction"]["salience_magnitude"].get("action_outcome") == "surprise_nats",
           failed)
    reg = parse_organs(organs_doc)
    _check("off: ranking ignores action_outcome magnitude", "action_outcome" not in reg.magnitude_rule, failed)
    _check("off: Goodhart line absent", goodhart_roundup_line([], live=False) is None, failed)

    line = track_record_line(
        families=[{"actor": "hub.world_pulse_read", "verb": "look", "p_hit": 0.04, "n": 461,
                   "readers": {"reverie": 16}}],
        goal={"target": "world:chat", "hours": 2, "verdict": "completed", "open": False},
        live=True,
    )
    on_frame = build_frame(PrimeStateV1(), FrameInputs(now=T, attention_schema="attention: quiet",
                                                       act_track_record=line))
    _check("on: frame names reverie", line is not None and "reverie" in on_frame, failed)
    _check("on: line sits after attention schema",
           on_frame.index("attention: quiet") < on_frame.index("HOW MY ACTS HAVE GONE"), failed)

    mix = {"reverie": 10, "curiosity": 8, "dream": 7}
    _check("on: hold lifts only when citing gate passes",
           is_held_output_used_act("action_outcome", used, citing={"reverie": 16}, live=True) is True
           and is_held_output_used_act("action_outcome", used, citing=mix, live=True) is False,
           failed)

    drops = use_drop_needs([{
        "actor": "thought.painting",
        "this_week": {"n": 100, "used": 4, "by_reader": {"reverie": 2, "curiosity": 2}},
        "last_week": {"n": 100, "used": 40, "by_reader": {"reverie": 30, "curiosity": 10}},
        "citing": mix,
    }], live=True)
    _check("on: use-drop names the reader that stopped",
           bool(drops) and "reverie" in drops[0][2], failed)

    on_seed = action_outcome_seed({"event_id": "action_outcome:9",
                                   "surprise_nats": 4.2,
                                   "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
                                   "claim_upheld": False}, live=True)
    low_seed = action_outcome_seed({"event_id": "action_outcome:low",
                                    "surprise_nats": 0.188,
                                    "payload": {"target_id": "thought.painting", "signal_id": "output_used"},
                                    "claim_upheld": False}, live=True)
    _check("on: seed refuses surprise under ln 10", low_seed is None, failed)
    _check("on: seed asks why the output went unused",
           on_seed is not None and "why" in on_seed.text.lower(), failed)

    rules = apply_magnitude_rules({"action_outcome": "surprise_nats"}, live=True)
    _check("on: ranking uses action_outcome surprise_nats",
           rules.get("action_outcome") == "surprise_nats", failed)

    g = goodhart_roundup_line([
        {"pair": "say_juniper_replied", "recent_n": 110, "recent_hit": 30,
         "prior_n": 110, "prior_hit": 68, "cite_recent": 0.40, "cite_prior": 0.10},
        {"pair": "ask_juniper_answered", "recent_n": 74, "recent_hit": 59,
         "prior_n": 74, "prior_hit": 59, "cite_recent": 0.40, "cite_prior": 0.10},
    ], live=True)
    _check("on: Goodhart watches say and ask",
           g is not None and "juniper_replied" in g and "juniper_answered" in g, failed)

    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("all checks passed; live cite of action_outcome remains UNVERIFIED while the switch is off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
