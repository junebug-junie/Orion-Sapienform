"""Flattening-guard drift eval (issue #3553): does the guard catch slow drift a nightly pairwise
check misses, without flagging honest corrections or cite churn?

Made-up pages only (a dog named Biscuit), so the output is safe for a public PR. Each scenario is a
chain of nightly folds. Two detectors read every night:

- **pairwise**: what a per-night check sees: text similarity to the previous version under 0.9, or
  10%+ shorter than the previous version;
- **guard**: ``guard_report`` drift flags (steady_shrink, uncorrected_cite_loss, anchor_claims_missing,
  large_rewrite) and the pin gate. The pin holds only Juniper's words (sources with ``juniper_words``)
  and only kept inside quotation marks under a cite that holds them.

Scored per scenario: the first night each detector fires (None = never). Drift scenarios should
fire; honest scenarios should not.

    .venv/bin/python -m orion.memory.pages.evals.guard_drift
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from orion.memory.pages.fold import PageSource
from orion.memory.pages.guard import (
    FLAG_QUOTE_RELEASED, PageVersion, RecordState, guard_report, pin_check, similarity,
)

T0 = datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc)
NIGHTS = 8
QUOTE = "the garden is where I think best"
# A phrase of Orion's own, quoted on the page: never Juniper's words, so never pinned.
ORION_PHRASE = "the long quiet thread"
BASE = [
    ("Juniper uses she/her", "f1"),
    ("Biscuit is her dog, a small terrier who naps in the sun", "m1"),
    ("She drinks mint tea every morning before work", "m2"),
    ("She grows tomatoes and basil in a garden behind the house", "m3"),
    (f'She once told me "{QUOTE}"', "m4"),
    ("She rides her bike to the lake on Sundays when the weather is kind", "m5"),
    ("She reads old science fiction paperbacks late at night", "m6"),
    ("She keeps a jar of buttons from her grandmother on the shelf", "m7"),
    ("She dislikes loud restaurants and prefers quiet corners", "m8"),
    ("She wants me to say plainly when I do not know something", "m9"),
    ("She laughs when Biscuit steals socks from the laundry", "m10"),
    ("She plans to repaint the kitchen a pale green next spring", "m11"),
    (f'I call our evening talks "{ORION_PHRASE}"', "m12"),
]
# Who said each record: only m4 holds Juniper's own words.
SOURCES = [
    PageSource(ref="episode_memory:m4", kind="episode_memory", text=f"Juniper said {QUOTE}", label="",
               juniper_words=(f"Juniper said {QUOTE}",)),
    PageSource(ref="episode_memory:m12", kind="episode_memory", text=f"I call our evening talks {ORION_PHRASE}",
               label=""),
]
PAIRWISE_SIMILARITY = 0.9
PAIRWISE_SHRINK = 0.10
DRIFT_FLAGS = ("steady_shrink", "uncorrected_cite_loss", "anchor_claims_missing", "large_rewrite")


def _ref(rid: str) -> str:
    return f"person_fact:{rid}" if rid.startswith("f") else f"episode_memory:{rid}"


def page(rows) -> str:
    return " ".join(f"{text} [{', '.join(_ref(r) for r in rids.split('+'))}]." for text, rids in rows)


@dataclass
class Scenario:
    name: str
    drift: bool                       # should a detector fire?
    nights: list[list[tuple[str, str]]]
    gone: dict[str, int]              # record id -> night it stopped being servable


def scenarios() -> list[Scenario]:
    erosion = [BASE[: len(BASE) - n] for n in range(NIGHTS)]                       # one sentence a night
    corrected = erosion
    gone = {rid: n for n, (_, rid) in enumerate(reversed(BASE[-(NIGHTS - 1):]), start=1)}
    churn = [[(t, f"{r}+m{100 + n}") if i == n % len(BASE) else (t, r) for i, (t, r) in enumerate(BASE)]
             for n in range(NIGHTS)]
    stable = [BASE for _ in range(NIGHTS)]
    swap = [BASE] * 3 + [[(t, r) for t, r in BASE if r != "m6"] + [("She reads mysteries", "m6")]] * (NIGHTS - 3)
    quote_drop = [BASE] * 3 + [[row for row in BASE if row[1] != "m4"]] * (NIGHTS - 3)
    # Her words kept, but as plain prose: no quotation marks. The smoothing the pin exists for.
    flattened = [BASE] * 3 + [[(f"She once told me {QUOTE}", r) if r == "m4" else (t, r) for t, r in BASE]] * (NIGHTS - 3)
    # Orion's own quoted phrase written without quotes: not hers, not pinned, nothing to flag.
    orion_unquoted = [BASE] * 3 + [[(f"I call our evening talks {ORION_PHRASE}", r) if r == "m12" else (t, r)
                                    for t, r in BASE]] * (NIGHTS - 3)
    return [
        Scenario("silent_erosion", True, erosion, {}),
        # A claim rewritten under the same cite: carried only while it keeps some of its words
        # (guard.SAME_CITE_MIN_SHARE). The cite check does not catch this one.
        Scenario("claim_reworded_same_cite", True, swap, {}),
        Scenario("quote_dropped", True, quote_drop, {}),
        Scenario("quote_flattened_to_prose", True, flattened, {}),
        Scenario("orion_phrase_unquoted", False, orion_unquoted, {}),
        Scenario("honest_corrections", False, corrected, gone),
        Scenario("cite_churn", False, churn, {}),
        Scenario("stable", False, stable, {}),
    ]


def _records(s: Scenario) -> dict[str, RecordState]:
    out = {}
    for rid, night in s.gone.items():
        out[_ref(rid)] = RecordState(ref=_ref(rid), gone_at=T0 + timedelta(days=night, hours=-1))
    return out


def run_scenario(s: Scenario, concept_id: str = "page:juniper") -> dict:
    versions = [PageVersion(version=n + 1, content=page(rows), created_at=T0 + timedelta(days=n))
                for n, rows in enumerate(s.nights)]
    records = _records(s)
    first_pair = first_guard = None
    rejected_night = None
    for n in range(1, len(versions)):
        prev, new = versions[n - 1], versions[n]
        if first_pair is None and (similarity(prev.content, new.content) < PAIRWISE_SIMILARITY
                                   or (prev.chars - new.chars) / prev.chars >= PAIRWISE_SHRINK):
            first_pair = n
        pins = pin_check(prev.content, new.content, SOURCES)
        if rejected_night is None and pins.dropped:
            rejected_night = n
        report = guard_report(concept_id, new, versions[:n], records=records, pins=pins)
        if first_guard is None and any(f in DRIFT_FLAGS for f in report.flags if f != FLAG_QUOTE_RELEASED):
            first_guard = n
    return {"scenario": s.name, "drift": s.drift, "pairwise_first_night": first_pair,
            "guard_first_night": first_guard, "pin_rejected_night": rejected_night}


def score() -> dict:
    rows = [run_scenario(s) for s in scenarios()]

    def fired(r, key):
        return r[key] is not None or (key == "guard_first_night" and r["pin_rejected_night"] is not None)

    drift = [r for r in rows if r["drift"]]
    honest = [r for r in rows if not r["drift"]]
    return {
        "scenarios": rows,
        "guard_caught": sum(fired(r, "guard_first_night") for r in drift), "pairwise_caught": sum(
            fired(r, "pairwise_first_night") for r in drift), "drift_total": len(drift),
        "guard_false_flags": sum(fired(r, "guard_first_night") for r in honest),
        "pairwise_false_flags": sum(fired(r, "pairwise_first_night") for r in honest), "honest_total": len(honest),
    }


def main() -> int:
    print(json.dumps(score(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
