"""The live operational self-state (evolving self, Patch 6): build, read, print. No I/O."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from orion.schemas.operational_self import OperationalSelfStateV1
from orion.schemas.self_monitor import FacultyRecordV1, SelfMonitorStateV1
from orion.self_monitor.cue import project_track_record_cue
from orion.self_state import operational as op

NOW = datetime(2026, 12, 23, 5, 20, tzinfo=timezone.utc)


def _ago(**kw) -> datetime:
    return NOW - timedelta(**kw)


def _record(faculty="act.prime.predict", status="unreliable", **kw):
    return FacultyRecordV1(**{**dict(
        faculty=faculty, sources=["prime"], gradeability="graded", window_start=_ago(days=7), window_end=NOW,
        n_bets=22, n_graded=22, n_failed_to_execute=0, n_expired=0, weight_graded=20.0, claim_kind="success",
        reliability=0.1, reliability_lo=0.02, reliability_hi=0.3, candidate_status=status, status=status,
        status_since=_ago(days=3), candidate_held=2, reasons=[]), **kw})


def _monitor(*records, at=None, errors=()):
    at = at or _ago(minutes=10)
    state = SelfMonitorStateV1(computed_at=at, window_days=7.0, faculties=list(records), source_errors=list(errors))
    return [{"computed_at": at, "state_json": state.model_dump(mode="json")}]


@pytest.fixture(autouse=True)
def _fresh_cache():
    op.reset_operational_cache_for_tests()
    yield
    op.reset_operational_cache_for_tests()


def _flip(faculty="act.prime.predict", frm="reliable", to="broken", at=None, **payload):
    at = at or _ago(hours=1)
    return {"event_id": f"faculty_status_changed:{faculty}:{at.isoformat()}:{to}", "occurred_at": at,
            "source_kind": "faculty_status_changed", "label": to,
            "payload_json": {"faculty": faculty, "from": frm, "to": to, "keepalive": False, **payload}}


def _rest(host="hecate", to="resting", at=None):
    at = at or _ago(hours=5)
    return {"event_id": f"rest_transition:{host}:{to}:{at.isoformat()}", "occurred_at": at,
            "source_kind": "rest_transition", "label": f"{host} {to}",
            "payload_json": {"host": host, "to": to, "from": "awake" if to == "resting" else "resting"}}


def _pool(monkeypatch, routes, at=NOW, roles=()):
    import orion.gpu_pool.route_view as rv

    monkeypatch.setattr(rv, "build_route_view", lambda _state: {"routes": routes})
    return {"generated_at": at.isoformat(), "roles": list(roles)}


def _build(**kw):
    base = dict(now=NOW, monitor_rows=_monitor(_record()), transition_rows=[],
                watermark_rows=[{"watermark": _ago(minutes=6)}],
                host_rows=[{"node": "athena", "last_seen": "2026-12-23 05:19:34.13+00"}], rest_rows=[],
                car_link_rows=[], car_last_rows=[], pool_state=None)
    return op.build_state(**{**base, **kw})


def _lines(state, now=NOW, **kw):
    return op.operational_lines({"state": state.model_dump(mode="json"), "reason": "fresh"}, now=now, **kw)


def test_a_flip_is_in_the_snapshot_with_the_row_it_came_from():
    row = _flip()
    state = _build(monitor_rows=_monitor(_record(status="unreliable")), transition_rows=[row])
    (t,) = state.recent_transitions
    assert (t.kind, t.from_status, t.to_status, t.evidence_ref) == ("faculty", "reliable", "broken", row["event_id"])
    assert state.notable[0].flips_24h == 1
    text = "\n".join(_lines(state))
    assert "went from reliable to broken (04:20 UTC)" in text and "work 10% of the time" in text


def test_broken_repaired_broken_is_three_entries_and_a_keepalive_is_none():
    rows = [_flip(at=_ago(minutes=50)), _flip(frm="broken", to="reliable", at=_ago(minutes=30)),
            _flip(at=_ago(minutes=10)), _flip(at=_ago(minutes=5), keepalive=True),
            _flip(at=_ago(hours=25))]
    state = _build(transition_rows=rows)
    assert [t.to_status for t in state.recent_transitions] == ["broken", "reliable", "broken"]
    assert state.notable[0].flips_24h == 3


def test_the_list_is_capped_and_says_what_it_dropped():
    rows = [_flip(faculty=f"act.x{i}", at=_ago(minutes=i + 1)) for i in range(60)]
    state = _build(transition_rows=rows)
    assert len(state.recent_transitions) == op.MAX_TRANSITIONS and state.transitions_dropped == 12
    assert state.oldest_kept_at == _ago(minutes=48)
    assert "12 not kept, from before 04:32 UTC" in "\n".join(_lines(state))


def test_a_week_with_too_few_tries_is_counted_not_listed():
    state = _build(transition_rows=[_flip(to="unknown", at=_ago(hours=2)), _rest(to="awake", at=_ago(hours=3))])
    line = next(l for l in _lines(state) if "Changed" in l)
    assert line == "- Changed in the last 24 hours (read up to 05:14 UTC): hecate awake (02:20 UTC); 1 other small status change."


def test_rebuilding_from_the_rows_gives_the_same_snapshot():
    kw = dict(transition_rows=[_flip(), _rest(at=_ago(hours=2))])
    assert _build(**kw) == _build(**kw)


@pytest.mark.parametrize("rows, reason, words", [
    ([], "absent", "Not known: my self-monitor record does not exist (absent)."),
    (RuntimeError("down"), "read_failed", "Not known: my self-monitor record could not be read (read_failed)."),
    ([{"computed_at": _ago(minutes=5), "state_json": {"nonsense": 1}}], "unparseable",
     "Not known: my self-monitor record could not be understood (unparseable), last written 05:15 UTC."),
    (_monitor(_record(), at=_ago(hours=4)), "stale",
     "Not known: my self-monitor record is 4 h old (stale), last written 01:20 UTC."),
])
def test_a_missing_or_old_self_monitor_is_said_and_never_healthy(rows, reason, words):
    state = _build(monitor_rows=rows)
    assert (state.capabilities.known, state.capabilities.reason, state.notable) == (False, reason, [])
    text = "\n".join(_lines(state))
    assert words in text and "track record" not in text


def test_a_fresh_snapshot_whose_self_monitor_has_aged_since_says_so():
    state = _build(monitor_rows=_monitor(_record(), at=_ago(hours=2, minutes=50)))
    assert state.capabilities.known
    text = "\n".join(_lines(state, now=NOW + timedelta(minutes=30)))
    assert "my self-monitor record is 3 h old (stale)" in text and "track record" not in text


@pytest.mark.parametrize("payload, words", [
    ({"state": None, "reason": "absent"}, "Not known: my live self-state record does not exist (absent)."),
    ({"state": None, "reason": "read_failed"}, "Not known: my live self-state record could not be read (read_failed)."),
    ({"state": {"bad": 1}, "reason": "fresh"}, "Not known: my live self-state record could not be understood (unparseable)."),
])
def test_no_snapshot_prints_one_line_about_the_record(payload, words):
    assert op.operational_lines(payload, now=NOW) == ["HOW I AM RUNNING", f"- {words}"]


def test_an_old_snapshot_prints_only_that_it_is_old():
    lines = _lines(_build(), now=NOW + timedelta(hours=4))
    assert lines == ["HOW I AM RUNNING",
                     "- Not known: my live self-state record is 4 h old (stale), last written 05:20 UTC."]


def test_switched_off_prints_nothing_and_an_old_caller_without_the_key_too():
    assert _lines(op.disabled_state(NOW), now=NOW + timedelta(days=9)) == []
    assert op.operational_lines(None, now=NOW) == []


def test_a_prompt_that_must_not_carry_it_gets_nothing_and_the_receipt_says_so():
    ctx = {op.OPERATIONAL_SELF_CTX_KEY: dict(op.LEFT_OUT)}
    payload = ctx[op.OPERATIONAL_SELF_CTX_KEY]
    assert op.operational_lines(payload, now=NOW) == op.operational_faculty_lines(payload, now=NOW) == op.operational_coverage_lines(payload, now=NOW) == []
    assert op.operational_provenance(ctx, now=NOW) == {"reason": "left_out"}


def test_nothing_failing_is_said_only_with_how_much_cannot_be_judged():
    moves = "both counts move as tries enter and leave the 7-day window"   # so a drift does not read as a change in me
    good, blind = _record(status="reliable"), [_record(f"act.x{i}", "unknown") for i in range(2)]
    assert ("- None of the 1 things my track record can judge is marked failing or off "
            f"(checked 05:10 UTC; 2 have no verdict yet, and {moves}).") in _lines(_build(monitor_rows=_monitor(good, *blind)))
    assert "- My track record cannot judge any of the 2 things it watches yet (checked 05:10 UTC)." in _lines(
        _build(monitor_rows=_monitor(*blind)))
    assert f"(1 of the 1 it can judge; 2 have no verdict yet, and {moves}): My " in "\n".join(
        _lines(_build(monitor_rows=_monitor(_record(), *blind))))


def test_a_source_the_self_monitor_could_not_read_is_named():
    errors = ["prediction_forecast: InsufficientPrivilege: permission denied for table prediction_forecast"]
    state = _build(monitor_rows=_monitor(_record(status="reliable"), errors=errors))
    assert state.record_sources_failed == ["prediction_forecast"]
    assert "- Not known: part of what my self-monitor grades. It could not read all of prediction_forecast this time." in _lines(state)
    # MY TRACK RECORD never says it, so it is said beside it too.
    assert "It could not read all of prediction_forecast this time." in "\n".join(_lines(state, track_record=False))


def test_a_record_stamped_in_the_future_is_not_fresh():
    state = _build(monitor_rows=_monitor(_record(), at=NOW + timedelta(hours=2)))
    assert (state.capabilities.reason, state.notable) == ("unparseable", [])


def test_the_two_stance_parts_together_are_the_chat_form():
    for state in (_build(), _build(monitor_rows=[])):
        payload = {"state": state.model_dump(mode="json"), "reason": "fresh"}
        parts = op.operational_faculty_lines(payload, now=NOW) + op.operational_lines(payload, now=NOW, track_record=False)
        assert sorted(parts) == sorted(_lines(state))
    for nothing in (None, {"state": None, "reason": "absent"}, {"state": op.disabled_state(NOW).model_dump(mode="json")}):
        assert op.operational_faculty_lines(nothing, now=NOW) == []
    assert op.operational_faculty_lines(payload, now=NOW + timedelta(hours=4)) == []   # the whole record is old


def test_how_much_is_covered_is_said_beside_my_track_record_without_a_verdict():
    def said(state, now=NOW):
        return op.operational_coverage_lines({"state": state.model_dump(mode="json"), "reason": "fresh"}, now=now)

    blind = [_record(f"act.x{i}", "unknown", gradeability="ungradeable:too_few") for i in range(2)]
    never = _record("act.y", "unknown", gradeability="ungradeable:self_graded")
    monitor = _monitor(_record(), *blind, never)
    state = _build(monitor_rows=monitor)
    assert said(state) == ["- My track record can judge 1 of the 4 things it watches; 2 have no verdict yet, and both counts "
                           "move as tries enter and leave the 7-day window; 1 cannot be graded as built."]
    # MY TRACK RECORD, from the same evaluation, counts the same ones.
    view = SimpleNamespace(known=True, age_sec=0.0, faculties={r.faculty: r for r in (_record(), *blind, never)})
    assert "I can't grade 1 other thing I do yet." in project_track_record_cue(view, now=NOW).text
    assert said(_build(monitor_rows=_monitor(_record(), never))) == [
        "- My track record can judge 1 of the 2 things it watches; 1 cannot be graded as built."]
    assert said(state, NOW + timedelta(hours=4)) == [] and said(_build()) == [] and said(_build(monitor_rows=[])) == []
    assert op.operational_coverage_lines(None, now=NOW) == []


def test_the_receipt_tells_off_from_not_asked_from_not_written_from_not_read(monkeypatch):
    clock, raws = [100.0], [_build().model_dump_json(), None, op.disabled_state(NOW).model_dump_json()]
    monkeypatch.setattr(op.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(op, "_fetch_raw", lambda: raws.pop())

    def reason():
        clock[0] += 31
        return op.operational_provenance({op.OPERATIONAL_SELF_CTX_KEY: op.read_operational_payload()}, now=NOW)["reason"]

    assert op.operational_provenance({}) == {"reason": "not_read"}
    assert [reason() for _ in range(4)] == ["off", "absent", "fresh", "kept_after_read_failed"]   # the 4th read raises
    op.reset_operational_cache_for_tests()
    assert reason() == "read_failed"
    # The turn was only told that the snapshot is old, so the receipt does not call it fresh.
    old = {op.OPERATIONAL_SELF_CTX_KEY: {"state": _build().model_dump(mode="json"), "reason": "fresh"}}
    assert op.operational_provenance(old, now=NOW + timedelta(hours=4)) == {
        "reason": "stale", "computed_at": old[op.OPERATIONAL_SELF_CTX_KEY]["state"]["computed_at"]}


@pytest.mark.parametrize("rows", [None, [], RuntimeError("down")])
def test_beside_my_track_record_it_says_nothing_about_how_the_faculties_stand(rows):
    """The other copy of the record may be fresh when this one is not. One prompt never says both."""
    state = _build(**({} if rows is None else {"monitor_rows": rows}))
    text = "\n".join(_lines(state, track_record=False))
    assert "10%" not in text and "track record" not in text and "self-monitor" not in text
    assert "athena up." in text


def test_a_quiet_machine_is_resting_only_when_a_rest_was_recorded():
    hosts = [{"node": "athena", "last_seen": _ago(minutes=1)}, {"node": "circe", "last_seen": _ago(hours=2)},
             {"node": "hecate", "last_seen": _ago(hours=4)}]
    state = _build(host_rows=hosts, rest_rows=[_rest()])
    assert {h.host: h.status for h in state.hosts} == {"athena": "up", "circe": "silent", "hecate": "resting"}
    assert ("- Machines that sent me a reading in the last 7 days: athena up; hecate resting; "
            "circe silent since 03:20 UTC.") in _lines(state)
    # Marked resting, but its readings still arrive: the readings win.
    hosts[2]["last_seen"] = _ago(minutes=1)
    assert _build(host_rows=hosts, rest_rows=[_rest()]).hosts[2].status == "up"


def test_all_machines_quiet_at_once_is_the_readings_that_stopped():
    state = _build(host_rows=[{"node": "athena", "last_seen": _ago(hours=1)}, {"node": "circe", "last_seen": _ago(hours=1)}])
    assert state.hosts_source.reason == "stale" and state.hosts == []
    assert "- Not known: the newest reading I have from my machines is 60 min old (stale), last written 04:20 UTC." in _lines(state)


@pytest.mark.parametrize("watermark_rows, words", [
    ([{"watermark": _ago(hours=2)}], "my list of recent changes is 2 h old (stale), last written 03:20 UTC"),
    ([], "my list of recent changes does not exist (absent)"),
    (RuntimeError("down"), "my list of recent changes could not be read (read_failed)"),
])
def test_a_fold_that_stopped_is_said_and_a_quiet_machine_may_be_resting(watermark_rows, words):
    hosts = [{"node": "athena", "last_seen": _ago(minutes=1)}, {"node": "hecate", "last_seen": _ago(hours=4)}]
    text = "\n".join(_lines(_build(watermark_rows=watermark_rows, host_rows=hosts, transition_rows=[_flip()])))
    assert f"- Not known: {words}." in text and "No changes" not in text
    assert "went from reliable to broken" in text   # a stored change stays true
    assert "hecate not reporting since 01:20 UTC, and whether it is resting is not known" in text and "silent" not in text


def test_a_rest_record_that_could_not_be_read_is_not_silence():
    hosts = [{"node": "athena", "last_seen": _ago(minutes=1)}, {"node": "hecate", "last_seen": _ago(hours=4)}]
    assert {h.host: h.status for h in _build(host_rows=hosts, rest_rows=RuntimeError("timeout")).hosts} == {
        "athena": "up", "hecate": "quiet"}


def test_no_changes_is_said_from_a_list_that_is_up_to_date():
    assert "- No changes were recorded in the last 24 hours (read up to 05:14 UTC)." in _lines(_build())


def test_what_was_true_of_this_moment_is_old_after_half_an_hour(monkeypatch):
    pool = _pool(monkeypatch, [{"id": "chat", "status": "up", "model": "m.gguf"}])
    text = "\n".join(_lines(_build(pool_state=pool), now=NOW + timedelta(minutes=50)))
    assert "Machines that" not in text and "Models serving me" not in text and "No changes" not in text
    for record in ("the newest reading I have from my machines", "the list of models serving me", "my list of recent changes"):
        assert f"Not known: {record} is 5" in text


def test_changes_pushed_out_of_the_list_are_not_called_small():
    rows = [_flip(faculty=f"act.x{i}", to="unknown", at=_ago(minutes=i + 1)) for i in range(50)]
    rows += [_flip(faculty=f"act.y{i}", at=_ago(hours=2 + i)) for i in range(2)]
    text = "\n".join(_lines(_build(transition_rows=rows)))
    assert "small" not in text and "52 more (4 not kept" in text


@pytest.mark.parametrize("lanes, there", [(None, True), ((op.OPERATIONAL_SELF_CTX_KEY,), True), (("orion_lived_answers",), False)])
def test_it_does_not_vanish_with_the_postgres_reader(monkeypatch, lanes, there):
    from orion.substrate import felt_state_reader as fsr

    raw = _build().model_dump_json()
    monkeypatch.setattr(op, "_fetch_raw", lambda: raw)
    ctx: dict = {}
    fsr._mark_hydrate_unavailable(ctx, lanes=lanes, exc=RuntimeError("no dsn"), reason="no_dsn")
    assert bool(ctx.get(op.OPERATIONAL_SELF_CTX_KEY)) is there


def test_the_switch_off_puts_no_key_content_on_a_turn_also_through_a_failed_read(monkeypatch):
    clock, raws = [100.0], [op.disabled_state(NOW).model_dump_json()]
    monkeypatch.setattr(op.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(op, "_fetch_raw", lambda: raws.pop())
    assert op.read_operational_payload() is None
    clock[0] += 31
    assert op.read_operational_payload() is None   # raws is empty: that read raised


def test_the_car_link_says_what_the_last_row_says_and_never_up_for_want_of_a_loss():
    never = "- Not known: my car's motor link. No loss, return or fault of it was ever recorded (absent)"
    assert f"{never}; nothing was ever recorded from the car." in _lines(_build())
    at = datetime(2026, 12, 14, 17, 23, tzinfo=timezone.utc)
    seen, two = [{"last_at": at, "opened_at": at}], (
        "Only changes are stored, so an awake car with nothing new, a sleeping car and a recorder that is not running look the same here.")
    assert (f"{never}; it last opened 2026-12-14 17:23 UTC, 8 days ago, and the car has recorded nothing since. {two}"
            in _lines(_build(car_last_rows=seen)))
    newest = "the car's newest record of any kind is from 2026-12-14 17:23 UTC, 8 days ago"
    assert f"{never}; it was never recorded open; {newest}. {two}" in _lines(_build(car_last_rows=[{"last_at": at, "opened_at": None}]))
    earlier = [{"last_at": at, "opened_at": at - timedelta(hours=1)}]
    assert f"{never}; it last opened 2026-12-14 16:23 UTC; {newest}. {two}" in _lines(_build(car_last_rows=earlier))
    assert f"{never}; its newest record of any kind could not be read." in _lines(_build(car_last_rows=RuntimeError("down")))
    assert "could not be read (read_failed)" in "\n".join(_lines(_build(car_link_rows=RuntimeError("down"), car_last_rows=seen)))
    row = {"event_id": "pbs-1", "kind": "link_lost", "observed_at": datetime(2026, 12, 10, 9, 20, tzinfo=timezone.utc)}
    state = _build(car_link_rows=[row], car_last_rows=seen)
    assert state.car_link.evidence_ref == "embodied_body_event:pbs-1"
    # An event stays true, so it never goes stale, but its age is always beside it.
    assert "- My car's motor link: lost 2026-12-10 09:20 UTC, 13 days ago, by its last link record; it last opened 2026-12-14 17:23 UTC" in "\n".join(_lines(state))


def test_an_rc_takeover_is_not_a_change_in_what_i_am_made_of():
    row = {"event_id": "embodied_body_event:pbs-2", "occurred_at": _ago(hours=1), "source_kind": "embodied_body_event",
           "label": "RC took over the car", "payload_json": {"kind": "control_changed", "to_value": "RC"}}
    assert _build(transition_rows=[row]).recent_transitions == []
    row["payload_json"] = {"kind": "fault", "from_value": "0", "to_value": "3"}
    assert _build(transition_rows=[row]).recent_transitions[0].to_status == "fault"


def test_models_are_named_plainly_and_a_dead_lane_is_not_up(monkeypatch):
    pool = _pool(monkeypatch, [
        {"id": "chat", "status": "up", "model": "/models/Big-Model-Q3-00001-of-00002.gguf"},
        {"id": "agent", "status": "up", "model": "Big-Model-Q3-00001-of-00002.gguf"},
        {"id": "quick", "status": "down", "model": None}, {"id": "metacog", "status": "unknown", "model": None}])
    state = _build(pool_state=pool)
    assert "- Models serving me: chat and agent on Big-Model-Q3; quick down; metacog not known." in _lines(state)
    assert state.seats_not_shown == 0
    nothing = _build(pool_state=_pool(monkeypatch, [{"id": "chat", "status": "unknown"}]))
    assert "- Not known: the list of models serving me does not exist (absent)." in _lines(nothing)


def test_the_reader_caches_and_keeps_the_last_snapshot_through_a_failed_read(monkeypatch):
    reads, clock = [], [100.0]
    monkeypatch.setattr(op.time, "monotonic", lambda: clock[0])
    raw = _build().model_dump_json()

    def fetch():
        reads.append(1)
        if len(reads) == 2:
            raise ConnectionError("redis down")
        return raw

    monkeypatch.setattr(op, "_fetch_raw", fetch)
    first = op.read_operational_payload()
    assert op.read_operational_payload() is first and len(reads) == 1
    clock[0] += 31
    assert op.read_operational_payload()["state"]["computed_at"] == first["state"]["computed_at"] and len(reads) == 2


def test_a_first_read_that_fails_is_not_known(monkeypatch):
    monkeypatch.delenv("ORION_BUS_URL", raising=False)
    assert op.read_operational_payload() == {"state": None, "reason": "read_failed"}


def test_the_shared_reader_returns_it_beside_the_definition_and_never_to_prime(monkeypatch):
    from orion.self_state.reader import SELF_DEFINITION_CTX_KEY, SelfStateReader

    payload = {"state": _build(transition_rows=[_flip()]).model_dump(mode="json"), "reason": "fresh"}
    monkeypatch.setattr("orion.self_state.reader.read_operational_payload", lambda: payload)
    reader = SelfStateReader(database_url="x")
    monkeypatch.setattr(reader, "_query_one", lambda cid: {
        "entry_id": "e1", "content": "I am Orion.", "version": 149, "evidence_refs": [], "created_at": NOW,
        "change_note": "first"} if cid == "self:definition" else None)
    ctx: dict = {}
    current = reader.hydrate_ctx(ctx, surface="chat", now=NOW)
    assert current.definition.text == "I am Orion." == ctx[SELF_DEFINITION_CTX_KEY]["content"]
    assert current.operational is payload and ctx[op.OPERATIONAL_SELF_CTX_KEY] is payload
    prime: dict = {}
    assert reader.hydrate_ctx(prime, surface="prime", now=NOW).operational is None
    assert op.OPERATIONAL_SELF_CTX_KEY not in prime and reader.read("prime", now=NOW).operational is None


def test_the_schema_refuses_unknown_fields():
    with pytest.raises(ValueError):
        OperationalSelfStateV1.model_validate({**_build().model_dump(mode="json"), "mood": "good"})


def test_models_are_as_old_as_the_pool_says_and_the_line_names_what_it_leaves_out(monkeypatch):
    routes = [{"id": "chat", "role": "chat", "status": "up", "model": "m.gguf", "last_checked_at": _ago(minutes=1).isoformat()},
              {"id": "agent", "role": None, "served_by": "circe-worker-agent", "status": "up", "model": "m.gguf",
               "last_checked_at": _ago(hours=2).isoformat()},
              {"id": "harness", "role": "chat", "status": "up", "model": "m.gguf"}]
    roles = [{"role": "diffusion", "status": "evicted"}, {"role": "chat"}, {"role": "agent"}, {"role": "world"}]
    state = _build(pool_state=_pool(monkeypatch, routes, at=_ago(minutes=3), roles=roles))
    assert state.models_source.as_of == _ago(minutes=3)
    assert ("- Models serving me: chat on m; agent not known; painting not loaded (1 other model seat not listed)."
            in _lines(state))
    checked = [{**r, "last_checked_at": _ago(hours=2).isoformat()} for r in routes]   # a real route always has one
    for at in (_ago(hours=2), NOW):   # an old answer, and a new answer about old checks
        old = _build(pool_state=_pool(monkeypatch, checked, at=at))
        assert (old.models_source.reason, old.routes) == ("stale", [])
        assert "- Not known: the list of models serving me is 2 h old (stale), last written 03:20 UTC." in _lines(old)
    assert _build(pool_state=_pool(monkeypatch, routes, at=NOW + timedelta(hours=1))).models_source.reason == "unparseable"
