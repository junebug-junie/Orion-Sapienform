"""An agenda made by the real rules (orion/prime/agenda.py), for the tests of what shows it: orion/prime/agenda_view.py,
``dig mind-now`` and the Hub panel with its browser eval. Fixed ids and times."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from itertools import count
from unittest.mock import patch

from orion.prime import agenda as ag
from orion.schemas.agenda import AgendaAnswerV1, AgendaFindingV1, CommissionedLookReportV1, CommissionedLookV1, PrimeAgendaV1

T0 = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
H = timedelta(hours=1)
DOCK, CHARGER = "referent:referent-11111111-1111-4111-8111-111111111111", "referent:referent-22222222-2222-4222-8222-222222222222"
NIGHT, TALK = "memory_episode:33333333-3333-4333-8333-333333333333", "chat_turn:44444444-4444-4444-8444-444444444444"
REGION = "chronicle:curiosity_run"
WORDS = {DOCK: "the dock", CHARGER: "the charger", NIGHT: "The car did not charge on Saturday night", TALK: "chat: did the car charge?"}


def finding(fid: str, things: list[str], label: str, **kw) -> AgendaFindingV1:
    base = dict(finding_id=fid, kind="connection", things=things, evidence_refs=[f"rec:{fid}"], upstream=f"rec:{fid}", source_keys=[f"rec:{fid}"],
                linked_refs=[], hub_things=[], chain_id=f"chain-{fid}", started_by_prime=False, names_prime_act=None, measure=1.0, found_at=T0,
                label=label, start_ref=things[0], domain="memory")
    if kw.get("kind") == "deviation":
        base |= dict(names_prime_act=False, region_id=things[0], region_status="changed", surprise_kind="surprisal", surprise_nats=4.2,
                     independent=True, acts_checked=3)
    return AgendaFindingV1(**{**base, **kw})


def busy(now: datetime = T0 + 5 * H) -> PrimeAgendaV1:
    """A ready thread, one Prime saw, one that forms, looks in every state, a refused answer, and one that closed."""
    n = count(1)
    with patch.object(ag, "new_id", lambda: f"id-{next(n):03d}"):
        a = ag.new_agenda(T0)
        a = ag.admit(a, [
            finding("f1", [DOCK, NIGHT], f"{DOCK} and {NIGHT} are joined through {CHARGER}"),
            finding("f2", [DOCK, TALK], f"{DOCK} and {TALK} are both joined to {CHARGER}, and no record joins them", kind="bridge"),
            finding("f3", [DOCK, CHARGER], f"{DOCK} and {CHARGER} are joined through {TALK}", started_by_prime=True, request_id="look-done"),
            finding("f4", [DOCK, NIGHT], f"{NIGHT} and {DOCK} are joined through {TALK}", upstream="rec:f1", source_keys=["rec:f1"]),
            finding("f5", [REGION], f"{REGION} changed: 4.2 nats against its own forecast", kind="deviation"),
            finding("f6", ["want:car"], "want:car and project:body are joined through prior:dock"),
        ], held={DOCK, "want:car"}, now=T0)
        thread = {i.finding_id: i.thread_id for i in a.items}
        a = ag.take_up(a, [thread["f5"]], shown_at=T0, now=T0 + H)

        def say(a, action, by="prime", at=T0 + H, **kw):
            return ag.answer(a, [AgendaAnswerV1(action=action, at=at, by=by, **kw)], shown_threads=None, shown_items=None, now=at)[0]

        a = say(a, "keep", thread_id=thread["f5"], reason="the runs stopped after the update")
        a = say(a, "set_aside", by="juniper", thread_id=thread["f6"], reason="the car is sold")
        a = say(a, "join", thread_id=thread["f1"], with_thread_id=thread["f6"])  # refused: it is closed
        for rid, ref, why in (("look-asked", CHARGER, "what happened to the charger after Saturday"), ("look-done", DOCK, "who else wrote about the dock"),
                              ("look-no", NIGHT, "the night the car stood outside")):
            a, why_not = ag.commission(a, CommissionedLookV1(request_id=rid, start_ref=ref, domain="memory", why=why, asked_at=T0 + H, thought_id="th1"), T0 + H)
            assert why_not is None
        a = ag.hear_looks(a, [CommissionedLookReportV1(request_id="look-done", state="done", work_id="w1", chain_id="c1", at=T0 + 2 * H),
                              CommissionedLookReportV1(request_id="look-no", state="refused", reason="nothing can be opened from there", at=T0 + 2 * H)], T0 + 2 * H)
    return a.model_copy(update={"as_of": now, "dropped": {"open_items": 7, "looked_at": 2}})


def long_one() -> PrimeAgendaV1:
    """Many threads, and one with many findings that have the longest labels."""
    n = count(1)
    with patch.object(ag, "new_id", lambda: f"id-{next(n):03d}"):
        wide = [finding(f"w{i}", [DOCK, f"act:{'0123456789abcdef' * 3}{i}"], (f"{DOCK} and " + f"act:{'0123456789abcdef' * 3}{i} are joined through " * 6)[:300])
                for i in range(40)]
        many = [finding(f"m{i}", [f"want:number-{i}"], f"want:number-{i} has been silent {i}.5 times its longest usual silence", kind="gap") for i in range(40)]
        return ag.admit(ag.new_agenda(T0), [*wide, *many], held={DOCK, *(f"want:number-{i}" for i in range(40))}, now=T0)


def upstream(agenda: PrimeAgendaV1, **kw) -> dict:
    """The reply of orion-mind's GET /agenda (services/orion-mind/app/prime_agenda.py agenda_view)."""
    return {"agenda": agenda.model_dump(mode="json"), "findings_read_at": agenda.as_of.isoformat(), "findings_error": None, "regions_read": True,
            "ripe": [t.thread_id for t in ag.ripe_threads(agenda)], "wakes": True, "wakes_used_24h": 3, "wakes_budget": 8, **kw}
