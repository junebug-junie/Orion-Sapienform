"""Every organ that emits gets a seat in Orion's now (issue #4752).

The now (orion.temporal_self.now.build_now) seats every organ once before any organ gets a second seat. That holds
only while there are at least as many seats as organs. With fewer, the last organ in the first pass loses its only
seat; the first pass breaks ties by rarity, so a rare new organ pushed chat out of 24 h windows (#4752). This gate
fails when an organ is added to config/integration/organs.yaml past NOW_MAX_ITEMS, instead of the new organ silently
taking a busy organ's seat. Fix by raising NOW_MAX_ITEMS (readers deploy before orion-durable-runs).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from orion.integration.organs import load_organs
from orion.schemas.temporal_self import NOW_DEFAULT_MAX_ITEMS, NOW_MAX_ITEMS, NOW_MAX_PER_ORGAN
from orion.temporal_self.now import NOW_MAX_PINNED, SHADOW_NOW_EXCLUDED_KINDS, build_now

REG = load_organs()
# Shadow-excluded organs (e.g. Feeling Patch 1) never take a seat in GET /temporal-self/now;
# once Patch 2 removes a kind from SHADOW_NOW_EXCLUDED_KINDS, this gate immediately enforces its seat.
EMITTING = [
    o for o in REG.organs
    if any(k not in SHADOW_NOW_EXCLUDED_KINDS for k in REG.kinds_of(o))
]
T = datetime(2026, 12, 9, 12, tzinfo=timezone.utc)


def test_now_has_a_seat_for_every_emitting_organ():
    assert NOW_MAX_ITEMS >= len(EMITTING), (
        f"{len(EMITTING)} organs emit experiences but the now has {NOW_MAX_ITEMS} seats: raise NOW_MAX_ITEMS "
        "(orion/schemas/temporal_self.py), readers deploy before orion-durable-runs")


def test_a_reader_that_pins_rows_still_seats_every_other_organ():
    # Pins (Prime hunger) take seats from the total cap; the reader's own organ is never shown.
    assert NOW_MAX_ITEMS - NOW_MAX_PINNED >= len(EMITTING) - 1
    # Also verify headroom covers shadow-excluded organs (e.g. Feeling Patch 2) once un-excluded.
    all_emitting = [o for o in REG.organs if REG.kinds_of(o)]
    assert NOW_MAX_ITEMS - NOW_MAX_PINNED >= len(all_emitting) - 1
    assert NOW_DEFAULT_MAX_ITEMS - NOW_MAX_PINNED >= len(all_emitting) - 1  # what is served, not only the ceiling (issue #5637)


def _row(eid: str, kind: str, *, kind_total: int) -> dict:
    return {"event_id": eid, "source_kind": kind, "occurred_at": T - timedelta(minutes=1), "label": eid,
            "verdict": None, "payload": {}, "related_refs": [], "salience": None, "surprise_nats": None,
            "kind_total": kind_total}


def test_busy_chat_keeps_its_seat_when_every_organ_has_rows_and_a_rare_one_arrives():
    # Every emitting organ has more rows than the organ cap; chat is the busiest, so it loses every rarity tie.
    for reader in ("prime", "dream", "curiosity"):
        rows = []
        for organ in EMITTING:
            kind = REG.kinds_of(organ)[0]
            total = 500 if organ == "chat" else 1
            rows += [_row(f"{kind}:{j}", kind, kind_total=total) for j in range(NOW_MAX_PER_ORGAN + 1)]
        now = build_now(rows, reader, since=T - timedelta(hours=24), as_of=T, shown_id="s", registry=REG,
                        max_items=NOW_MAX_ITEMS)
        seated = {i.organ for i in now.items}
        assert seated == set(EMITTING) - {reader}, sorted(set(EMITTING) - {reader} - seated)
        assert len(now.items) == min(NOW_MAX_ITEMS, NOW_MAX_PER_ORGAN * (len(EMITTING) - 1))


def test_at_the_old_twelve_seats_the_rare_organs_push_chat_out():
    # The #4752 failure, reproduced at the old cap: so the test above is not passing for some other reason.
    rows = []
    for organ in EMITTING:
        kind = REG.kinds_of(organ)[0]
        rows += [_row(f"{kind}:{j}", kind, kind_total=500 if organ == "chat" else 1) for j in range(3)]
    now = build_now(rows, "prime", since=T - timedelta(hours=24), as_of=T, shown_id="s", registry=REG, max_items=12)
    assert "chat" not in {i.organ for i in now.items}


def test_an_older_reader_keeps_the_first_items_of_a_longer_now():
    from orion.schemas.temporal_self import coerce_temporal_now

    item = {"organ": "chat", "source_kind": "chat_turn", "label": "x", "occurred_at": T.isoformat()}
    body = {"shown_id": "s", "reader_organ": "prime", "since": T.isoformat(), "as_of": T.isoformat(),
            "items": [dict(item, event_id=f"chat_turn:{j}") for j in range(NOW_MAX_ITEMS + 5)]}
    now = coerce_temporal_now(body)
    assert now is not None
    assert [i.event_id for i in now.items] == [f"chat_turn:{j}" for j in range(NOW_MAX_ITEMS)]
    assert now.dropped_by_total_cap == 5


def test_a_dream_carry_step_keeps_the_first_items_of_a_longer_now():
    from orion.schemas.dream_carry import DreamCarryStepRequestV1

    long = [{"event_id": f"chat_turn:{j}", "organ": "chat", "label": "x"} for j in range(NOW_MAX_ITEMS + 6)]
    kept = DreamCarryStepRequestV1._keep_first_now_items(long)
    assert [i["event_id"] for i in kept] == [f"chat_turn:{j}" for j in range(NOW_MAX_ITEMS)]
    assert DreamCarryStepRequestV1.model_fields["now"].metadata  # max_length still guards the field after the cut
