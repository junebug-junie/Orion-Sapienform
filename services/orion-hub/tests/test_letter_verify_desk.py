"""The live check of a merged letter fix in Hub: the merge, the offer, the order, the start notice, the evidence-gated
verdict, the deploy it waits for, and what Curiosity is told.

Fake Postgres, Redis, GitHub, git, docker, outreach and durable-runs. The desks, the routes and the pure rules are real."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date, timedelta

import pytest
from test_letter_chore_desk import DAY, NOW, World, go

from orion.chores import letter_chore as lc
from orion.chores import letter_verify as lv
from orion.chores.turn import DEFAULT_REPO
from orion.curiosity.focus import JUNIPER_PROTECTED, PENDING_KEPT, QUEUED_EARLIER, FocusRefused
from orion.schemas.intention import IntentionDeliverV1, IntentionOrderV1, intention_correlation_id, intention_run_id
from scripts.intention_order import DELIVERED_SQL
from scripts.letter_chore_desk import RECEIPTS_SQL, RUN_EVENTS_SQL
from scripts.letter_verify_desk import ACT_EXISTS_SQL, EVIDENCE_SQL, GRANTED_SQL, docker_time

PR = 5800
URL = f"https://github.com/{DEFAULT_REPO}/pull/{PR}"
MERGED = NOW - timedelta(hours=1)
H, M = timedelta(hours=1), timedelta(minutes=1)
SESSION = "juniper-tab"
ACT = "act_0123456789abcdef01234567"
PSQL = "psql '$ORION_CURIOSITY_PG_DSN' -Atc \"SELECT x FROM t WHERE id = 'act_live_row_1'\""


def ref(k=1):
    return lv.event_ref(DAY, PR, k)


def cid(k=1):
    return lv.concern_id_for(DAY, PR, k)


class Out:
    """Juniper's chat. A stored line is a chat_history_log row at once."""

    def __init__(self, world):
        self.world, self.sent, self.reason, self.offers, self.recorded = world, True, "sent", [], []
        self.keys = []

    def juniper_session_id(self):
        return self.world.session

    async def economy_admit(self, *, door, key, **kw):
        self.keys.append(key)
        return True, {}

    async def economy_done(self, **kw):
        return None

    async def offer_message(self, **kw):
        self.offers.append(kw)
        if self.sent:
            self.world.chat.add((kw["correlation_id"], kw["session_id"]))
        return {"outreach": self.sent, "reason": self.reason}

    async def record_in_thread(self, **kw):
        self.recorded.append(kw)
        self.world.chat.add((kw["correlation_id"], kw["session_id"]))
        return True


class CheckWorld(World):
    def __init__(self):
        super().__init__()
        self.now, self.session, self.chat, self.out = NOW, SESSION, set(), Out(self)
        self.pull = {"merged_at": MERGED.isoformat(), "merge_commit_sha": "abc123", "title": "Fix the gate"}
        self.evidence, self.acts, self.commands = {}, {ACT}, []
        self.ancestor, self.files, self.built, self.created, self.touched = 0, ["orion/x.py"], MERGED + 10 * M, MERGED + 10 * M, "orion-hub\tbuild\n"
        self.pulled, self.granted, self.docker_down = MERGED + 5 * M, None, ()
        self.add("review", None, NOW - 5 * H, pr_url=URL)

    def add(self, verdict, attempt, at, **more):
        payload = {"day": DAY, **({"attempt": attempt} if attempt else {}), **more}
        self.write({"event_id": lc.event_id(DAY, verdict, attempt), "verdict": verdict, "occurred_at": at, "payload": payload})

    def write(self, body):
        if any(r["event_id"] == body["event_id"] for r in self.rows):
            return self.store_rows  # ON CONFLICT DO NOTHING
        return super().write(body)

    async def fetchval(self, sql, *args):
        if sql == DELIVERED_SQL:
            return 1 if args in self.chat else None
        if sql == GRANTED_SQL:
            return self.granted
        if sql == ACT_EXISTS_SQL:
            return 1 if args[0] in self.acts else None
        return await super().fetchval(sql, *args)

    async def fetchrow(self, sql, arg):
        if sql in EVIDENCE_SQL.values():
            return self.evidence.get(arg)
        return await super().fetchrow(sql, arg)

    async def fetch(self, sql, arg):
        if sql in (RECEIPTS_SQL, RUN_EVENTS_SQL):
            return self.traces if sql == RECEIPTS_SQL else self.run_events
        return await super().fetch(sql, arg)

    async def read_pull(self, url):
        assert url == URL
        if isinstance(self.pull, Exception):
            raise self.pull
        return self.pull

    async def read_files(self, url):
        return self.files

    async def command(self, argv):
        self.commands.append(argv)
        if argv[0] == "git" and "log" in argv:  # HEAD held the merge from the second line on
            return 0, "".join(f"{sha} HEAD@{{{int(at.timestamp())}}}\n" for sha, at in (
                ("head9", self.pulled + 90 * H), ("next1", self.pulled), ("old00", MERGED - H)))
        if argv[0] == "git" and "rev-list" in argv:
            return 0, "head9\nnext1\n"
        if argv[0] == "git":
            return self.ancestor, ""
        if argv[0] == "python3":
            return 0, self.touched
        if argv[1] == "ps":
            return (1, "") if "ps" in self.docker_down else (0, "c1\nc2\n")
        if argv[1] in self.docker_down:
            return -1, ""
        if argv[1] == "inspect":
            return 1, (f'"{self.created.isoformat()}" sha256:i "/mnt/scripts/x/services/orion-hub"\n'
                       f'"{self.created.isoformat()}" sha256:other ""\n')
        return 0, f"sha256:i {self.built.isoformat()}\n"

    def desk(self, **kw):
        from scripts.letter_chore_desk import LetterChoreDesk
        from orion.privacy.personal_terms import _h

        return LetterChoreDesk(pool_provider=lambda: self, redis_provider=lambda: self.redis, durable_runs_url="http://dr",
                               clock=lambda: self.now, event_writer=self.write, hashes_loader=lambda: {_h("zebulon")},
                               http=self.http, pull_reader=self.read_pull, files_reader=self.read_files, runner=self.command,
                               outreach_provider=lambda: self.out)

    def intentions(self, **kw):
        return super().intentions(outreach_provider=lambda: self.out, **kw)

    def status(self):
        async def ask():
            desk = self.desk()
            got = await desk.status()
            if desk.verify._deploy_task is not None:
                await desk.verify._deploy_task
            return got
        return go(ask())

    def last(self):
        return self.rows[-1]["verdict"], self.rows[-1]["payload"]

    @property
    def card(self):
        return lc.card_of(self.progress, DAY).get("verify") or {}


# In a run of the whole folder another test can load Hub's scripts anew. The desks import each other late, so without this
# they would get a second copy, whose errors the routes do not know.
SCRIPTS = {name: mod for name, mod in sys.modules.items() if name == "scripts" or name.startswith("scripts.")}


@pytest.fixture
def world(monkeypatch):
    for name, mod in SCRIPTS.items():
        monkeypatch.setitem(sys.modules, name, mod)
    w = CheckWorld()
    w.focus, w.focus_error = [], None

    async def queue(pool, **kw):
        w.focus.append(kw)
        if w.focus_error:
            raise w.focus_error

    monkeypatch.setattr("orion.curiosity.focus.queue_focus", queue)
    return w


def order(k=1):
    return IntentionOrderV1(concern_id=cid(k), event_ref=ref(k), run_id=intention_run_id(cid(k)),
                            correlation_id=intention_correlation_id(cid(k)), prime_act_id=ACT, why="I want to know")


def deliver(k=1):
    return IntentionDeliverV1(concern_id=cid(k), run_id=intention_run_id(cid(k)), correlation_id=intention_correlation_id(cid(k)),
                              route="letter_verify_chat", route_target=SESSION)


def replied(world, text, *, commands=(PSQL,), turn="turn-9"):
    world.run = {"status": "completed", "created_at": world.now.isoformat(),
                 "harness_steps": {"carry": {"text": text, "turn_correlation_id": turn}}}
    world.traces = [{"correlation_id": turn, "receipts": json.dumps(
        [{"url": c, "kind": "command", "result_chars": 40, "result_error_lines": 0} for c in commands])}]


def running(world, k=1):
    """Merged, offered, taken, and its start told."""
    world.status()
    assert go(world.intentions().order(order(k))).status == "submitted"


def verdict(world, text, k=1, **kw):
    replied(world, text, **kw)
    desk = world.intentions()
    assert go(desk.deliver(deliver(k))).status == "published"
    return go(desk.deliver(deliver(k)))


FIXED = "I looked.\nEVIDENCE: sql SELECT x FROM t WHERE id = 'act_live_row_1'\nFIXED_CONFIRMED: the gate holds"


# --- the merge and the offer ----------------------------------------------------------------------


def test_a_merge_makes_the_fix_done_and_offers_its_check_in_the_same_answer(world):
    got = world.status()
    assert got["verify"] == ref() and got["error"] is None
    kind, body = world.last()
    assert (kind, body["pr_number"], body["merge_commit_sha"]) == ("done", PR, "abc123")
    assert world.rows[-1]["occurred_at"] == MERGED and world.card["title"] == "Fix the gate"
    world.redis.values.clear()  # the string is lost: the rows still say it
    again = world.status()
    assert again["verify"] == ref() and again["states"] == {DAY: "done"} and len(world.rows) == 2


@pytest.mark.parametrize("pull", [None, {"merged_at": None}, {"merged": True}, RuntimeError("down")])
def test_no_merge_time_is_no_merge_and_never_stops_the_offer_of_a_fix(world, pull):
    world.pull = pull
    got = world.status()
    assert (got["verify"], got["day"], got["error"]) == (None, DAY, None) and len(world.rows) == 1


def test_the_check_of_the_older_letter_is_offered_first(world):
    world.status()
    older = "2026-12-20"
    world.write({"event_id": "older", "verdict": "done", "occurred_at": MERGED, "payload": {
        "day": older, "pr_number": 5799, "pr_url": URL, "merged_at": MERGED.isoformat(), "merge_commit_sha": "abc"}})
    assert world.status()["verify"] == lv.event_ref(older, 5799, 1)


def test_a_slow_github_is_left_for_the_next_poll(world, monkeypatch):
    monkeypatch.setitem(type(world.desk().verify).status.__globals__, "GITHUB_BUDGET_SEC", 0.01)

    async def slow(url):
        await asyncio.sleep(5)

    world.read_pull = slow
    assert world.status()["verify"] is None


def test_a_check_that_breaks_does_not_stop_the_offer_of_a_fix(world, monkeypatch):
    monkeypatch.setattr(lv, "state_of", lambda rows: 1 / 0)
    assert world.status()["day"] == DAY


def test_a_merged_fix_still_answers_as_the_pull_request_it_delivered(world):
    world.status()
    req = IntentionDeliverV1(concern_id=lc.concern_id_for(DAY), run_id="intention-x", correlation_id="c",
                             route="letter_chore_pr", route_target=DAY)
    world.run = {"status": "completed"}
    assert go(world.intentions().deliver(req)).detail == f"pull request {URL}"


def test_an_offer_and_a_no_are_stored_by_attempt_and_a_no_ends_it(world):
    world.status()
    c = world.client()
    for verb in ("verify_offered", "verify_offered", "verify_refused"):
        r = c.post("/api/chores/letter/lived", json={"verb": verb, "day": DAY, "ref": ref(), "seated": True})
        assert r.json() == {"stored": True}
    assert world.verdicts()[2:] == ["verify_offered", "verify_refused"] and world.last()[1]["attempt"] == 1
    late = c.post("/api/chores/letter/lived", json={"verb": "verify_refused", "day": DAY, "ref": ref()})
    assert late.json() == {"stored": True}  # its answer was lost, and Prime sends it again
    assert world.status()["verify"] is None
    assert go(world.intentions().order(order())).status == "refused"


@pytest.mark.parametrize("bad", [ref(2), f"letter_verify:{DAY}:pr1:a1", "letter_verify:x", None])
def test_only_the_open_attempt_of_a_merged_fix_is_accepted(world, bad):
    world.status()
    r = world.client().post("/api/chores/letter/lived", json={"verb": "verify_offered", "day": DAY, "ref": bad})
    assert r.status_code == 422 and len(world.rows) == 2


# --- the order ------------------------------------------------------------------------------------


def test_the_check_goes_through_cortex_at_system_priority_and_its_start_is_told_once(world):
    world.status()
    result = go(world.intentions().order(order()))
    assert (result.status, result.source, result.route, result.route_target) == (
        "submitted", "letter_verify", "letter_verify_chat", SESSION)
    [request] = world.kicked
    assert request.admission.priority == "system" and request.brief.prompt.startswith(f"prime_concern:{cid()}")
    assert "abc123" in request.brief.prompt and world.last()[0] == "verify_taken" and world.last()[1]["act_id"] == ACT
    [told] = world.out.offers
    assert told["session_id"] == SESSION and told["correlation_id"] == lv.start_correlation_id(PR, 1) != order().correlation_id
    assert (order().correlation_id, SESSION) not in world.chat
    world.run, world.session = {"status": "running", "created_at": NOW.isoformat()}, "another-tab"
    again = go(world.intentions().order(order()))
    assert again.status == "exists" and again.route_target == SESSION and len(world.out.offers) == 1


def test_a_run_that_already_exists_is_stored_as_taken_and_told(world):
    world.status()
    world.run = {"status": "running", "created_at": NOW.isoformat()}  # Cortex took it, and its answer was lost
    assert go(world.intentions().order(order())).status == "exists" and world.kicked == []
    assert world.last()[0] == "verify_taken" and world.rows[-1]["occurred_at"] == NOW and len(world.out.offers) == 1


def test_a_run_whose_check_is_no_longer_open_is_still_followed_and_told(world):
    """Prime sends the order again because the answer was lost. The run says its own route, so nothing here refuses it."""
    world.status()
    world.add("not_deployed", 1, NOW)  # attempt 1 has ended, so Hub's own row for it is gone
    world.run = {"status": "running", "created_at": NOW.isoformat(),
                 "carry": {"route": "letter_verify_chat", "route_target": SESSION}}
    result = go(world.intentions().order(order()))
    assert (result.status, result.route_target) == ("exists", SESSION) and world.kicked == [] and len(world.out.offers) == 1


def test_a_run_that_exists_waits_for_hubs_store_before_its_start_is_said(world, monkeypatch):
    """``exists`` ends the asking, so an answer given while the store is away would lose the yes and the notice for good."""
    from scripts.letter_chore_desk import LetterChoreUnavailable

    world.status()
    world.run = {"status": "running", "created_at": NOW.isoformat(),
                 "carry": {"route": "letter_verify_chat", "route_target": SESSION}}

    async def away(*a, **k):
        raise LetterChoreUnavailable("the store is away")

    with monkeypatch.context() as m:
        m.setattr("scripts.letter_verify_desk.LetterVerifyDesk._stand", away)
        assert go(world.intentions().order(order())).status == "unavailable" and world.out.offers == []
    assert go(world.intentions().order(order())).status == "exists"
    assert world.last()[0] == "verify_taken" and len(world.out.offers) == 1


def test_a_held_start_notice_is_written_to_the_chat_and_a_refused_one_is_not(world):
    world.out.sent, world.out.reason = False, "quiet_hours"
    running(world)
    assert len(world.out.recorded) == 1


def test_a_start_notice_a_content_guard_refused_is_not_written(world):
    world.out.sent, world.out.reason = False, "named_ungrounded_signal"
    running(world)
    assert world.out.recorded == [] and world.verdicts()[-1] == "verify_taken"


def test_no_chat_to_report_to_is_asked_again(world):
    world.session = ""
    world.status()
    assert go(world.intentions().order(order())).status == "unavailable" and world.kicked == []


# --- the verdict ----------------------------------------------------------------------------------


def test_a_confirmed_fix_is_told_once_then_stored_with_its_evidence_and_passed_to_curiosity(world):
    running(world)
    result = verdict(world, FIXED)
    assert (result.status, result.stored, result.detail) == ("already_delivered", True, "verified fixed: the gate holds")
    kind, body = world.last()
    assert kind == "verified_fixed" and body["evidence"].startswith("sql SELECT x") and body["result_chars"] == 40
    assert (body["pr_number"], body["pr_url"], body["act_id"], body["attempt"]) == (PR, URL, ACT, 1)
    assert [o["correlation_id"] for o in world.out.offers].count(order().correlation_id) == 1
    assert len(world.out.keys) == len(set(world.out.keys)) == 2  # the start notice does not use up the reply's own send
    n = len(world.rows)
    assert go(world.intentions().deliver(deliver())).detail == result.detail and len(world.rows) == n  # after a restart
    world.now += H
    world.status()
    world.status()
    [told] = world.focus
    assert told["chat_correlation_id"] == f"letter_verify:{PR}" and told["refs"] == [{"kind": "act", "id": ACT}]
    assert told["origin"] == "self" and told["keep_pending"] is True and "the gate holds" in told["question"]


def test_nothing_is_stored_before_the_reply_is_in_the_chat(world):
    running(world)
    replied(world, FIXED)
    n = len(world.rows)
    world.out.sent, world.out.reason = False, "orion_passed"
    assert go(world.intentions().deliver(deliver())).status == "failed" and len(world.rows) == n and world.focus == []


@pytest.mark.parametrize("evidence, cause", [
    ("act:<act id>", "evidence_no_receipt"),
    ("act:act_unknown_1", "evidence_not_stored"),
    ("14 rows", "evidence_no_receipt"),
    ("act:act_old_0001", "evidence_before_merge"),
    ("act:act_not_named", "evidence_not_looked_up"),
    ("corr:turn-9", "evidence_own_record"),
    ("act:act_own_take_on", "evidence_own_record"),
    ("act:act_same_turn", "evidence_own_record"),
    ("experience:letter_chore:own", "evidence_own_record"),
    ("experience:day_letter:2026-12-24", "evidence_own_record"),
    ("experience:tse_other_letter", "evidence_own_record"),
    ("sql SELECT something else", "evidence_no_receipt"),
    ("", "evidence_none"),
    ("dig act act_old_0001", "evidence_before_merge"),
    ("dig act act_own_take_on", "evidence_own_record"),
    ("dig mind-now --turn turn-9", "evidence_own_record"),
    ("sql SELECT * FROM temporal_self_event WHERE source_kind = 'letter_chore'", "evidence_own_record"),
    ("sql SELECT 1", "evidence_no_table"),
    ("sql SELECT letter_date FROM orion_day_letter WHERE letter_date = '2026-12-20'", "evidence_own_record"),
])
def test_evidence_that_does_not_hold_is_unclear_and_curiosity_is_not_told(world, evidence, cause):
    running(world)
    fresh = NOW + timedelta(minutes=5)
    world.evidence = {
        "act_old_0001": {"at": MERGED - H, "text": ""}, "act_not_named": {"at": fresh, "text": ""},
        "turn-9": {"at": fresh, "text": f"intention_carry:{cid()}"}, "act_own_take_on": {"at": fresh, "text": f"intention:{cid()}"},
        "act_same_turn": {"at": fresh, "text": "turn-9"}, "letter_chore:own": {"at": fresh, "source_kind": "letter_chore", "text": ""},
        "day_letter:2026-12-24": {"at": fresh, "source_kind": None, "text": ""}, "tse_other_letter": {"at": fresh, "source_kind": "day_letter", "text": ""}}
    seen = [f"python -P -m orion.dig act {x}" for x in world.evidence if x != "act_not_named"]
    line = f"EVIDENCE: {evidence}\n" if evidence else ""
    result = verdict(world, f"{line}FIXED_CONFIRMED: it works", commands=[
        PSQL, *seen, "python -P -m orion.dig mind-now --turn turn-9",
        "psql x -Atc \"SELECT * FROM temporal_self_event WHERE source_kind = 'letter_chore'\"", "psql x -Atc 'SELECT 1'",
        "psql x -Atc \"SELECT letter_date FROM orion_day_letter WHERE letter_date = '2026-12-20'\""])
    assert result.detail.startswith("unclear: it said fixed, but ") and world.last()[0] == "verify_unclear"
    assert world.last()[1]["cause"] == cause
    world.status()
    assert world.focus == []


def test_a_stored_row_from_after_the_merge_that_the_turn_looked_up_counts(world):
    running(world)
    world.evidence = {"act_live_row_1": {"at": NOW, "text": "prime make"}}
    assert verdict(world, "EVIDENCE: act:act_live_row_1\nFIXED_CONFIRMED: ok").detail == "verified fixed: ok"


def test_a_dig_of_one_stored_act_from_after_the_pull_counts(world):
    running(world)
    world.evidence = {"act_live_row_1": {"at": NOW, "text": "prime make"}}
    said = verdict(world, "EVIDENCE: dig act act_live_row_1\nFIXED_CONFIRMED: ok", commands=["python -P -m orion.dig act act_live_row_1"])
    assert said.detail == "verified fixed: ok" and world.last()[1]["result_chars"] == 40


def test_the_real_evidence_queries_carry_every_id_a_row_has():
    # In one live week every metacog_observation and gpu_wait row named its turn only in correlation_id.
    for column in ("source_ref", "subject_ref", "correlation_id", "related_refs", "payload_json"):
        assert column in EVIDENCE_SQL["experience"]
    for column in ("object_ref", "correlation_id", "trace_id", "parent_act_id"):
        assert column in EVIDENCE_SQL["act"]


@pytest.mark.parametrize("change", ["not pulled", "old build", "built before the pull", "not running"])
def test_a_yes_while_the_fix_does_not_run_is_not_deployed_and_tried_again(world, change):
    running(world)
    if change == "not pulled":
        world.ancestor = 1
    elif change == "old build":
        world.built = world.created = MERGED - H
    elif change == "not running":
        world.touched = "orion-voice\tbuild\n"
    else:
        world.pulled = MERGED + 20 * M
    world.granted = NOW + 5 * M
    said = verdict(world, FIXED)
    assert said.detail.startswith("not deployed (attempt 1): it said fixed, but")
    assert world.last()[0] == "not_deployed" and world.last()[1]["looked_at"] == world.granted.isoformat()
    assert world.last()[1]["cause"] == "build_not_running"  # Hub decided this, not the reply
    world.now += 7 * H
    assert world.status()["verify"] == ref(2) and world.focus == []


@pytest.mark.parametrize("down, up", [*(({"docker_down": (x,)}, {"docker_down": ()}) for x in ("ps", "inspect", "image")), ({"ancestor": -1}, {"ancestor": 0}),
                                      ({"files": None}, {"files": ["orion/x.py"]})])
def test_a_yes_is_judged_later_when_the_machine_could_not_be_read(world, down, up):
    running(world)
    replied(world, FIXED)
    vars(world).update(down)
    desk = world.intentions()
    go(desk.deliver(deliver()))
    assert go(desk.deliver(deliver())).status == "unavailable" and world.last()[0] == "verify_taken"
    vars(world).update(up)
    assert go(desk.deliver(deliver())).detail.startswith("verified fixed: ")


def test_a_fix_no_service_here_is_built_for_is_judged_by_its_evidence(world):
    running(world)
    world.touched, world.files = "", ["scripts/tool.py", "services/orion-sql-db/manual_migration_x.sql"]
    assert verdict(world, FIXED).detail == "verified fixed: the gate holds"


@pytest.mark.parametrize("path", ["orion/bus/channels.yaml", "config/physiology/contract.yaml"])
def test_shared_code_no_service_is_known_to_run_is_never_confirmed(world, path):
    running(world)
    world.touched, world.files = "", [path, "scripts/tool.py"]
    assert verdict(world, FIXED).detail == "unclear: it said fixed, but no service is known to run the files it changed"
    assert (world.last()[0], world.last()[1]["cause"]) == ("verify_unclear", "no_known_service") and world.focus == []


def test_a_letter_older_than_the_window_keeps_its_card_so_its_start_is_told_once(world):
    """The pull request waited ten weeks. Its early rows are out of the window and 70 newer letters have cards."""
    world.rows.clear()
    newer = {(date.fromisoformat(DAY) + timedelta(days=k)).isoformat(): {"state": "nothing_to_fix"} for k in range(1, 71)}
    world.redis.values[lc.PROGRESS_KEY] = json.dumps({"letters": {DAY: {"state": "review", "pr": URL}, **newer}})
    running(world)
    assert world.status()["verify"] is None  # taken, and not offered again
    world.run = {"status": "running", "created_at": world.now.isoformat()}
    assert go(world.intentions().order(order())).status == "exists"
    assert len(world.out.offers) == 1 and world.card["start_told_attempt"] == 1
    for k in range(1, lv.MAX_ATTEMPTS + 1):  # every try is used, the last one near the end of the 14 days
        world.add("not_deployed", k, MERGED + (330 if k > 3 else 7 * k) * H)
    assert world.status()["verify"] is None and world.card["start_told_attempt"] == 1
    world.now = MERGED + timedelta(days=16)
    world.status()
    assert world.last()[0] == "unverified_expired" and len(world.out.recorded) == 1
    world.status()
    assert world.verdicts().count("unverified_expired") == 1


def test_a_fix_this_machine_cannot_see_is_never_confirmed(world):
    running(world)
    world.touched, world.files = "", ["services/orion-llamacpp-host/app/main.py"]
    said = verdict(world, FIXED)
    assert said.detail == "unclear: it said fixed, but Hub cannot see from this machine whether orion-llamacpp-host runs it"
    assert (world.last()[0], world.last()[1]["cause"]) == ("verify_unclear", "other_machine")
    assert world.status()["verify"] is None and world.focus == []


@pytest.mark.parametrize("path, built, said", [
    ("app/main.py", MERGED + 10 * M, "verified fixed"), ("app/main.py", MERGED - 9 * H, "not deployed"),
    ("docker-compose.yml", MERGED - 9 * H, "verified fixed")])
def test_a_service_no_plan_names_but_that_runs_here_is_judged_like_any_other(world, path, built, said):
    running(world)
    world.touched, world.files, world.built = "", [f"services/orion-hub/{path}"], built
    assert verdict(world, FIXED).detail.startswith(said)


def test_a_compose_change_needs_a_new_container_and_a_test_needs_nothing(world):
    running(world)
    world.files = ["services/orion-hub/docker-compose.yml", "services/orion-mind/tests/test_x.py"]
    world.built = MERGED - 9 * H  # the image did not change
    assert verdict(world, FIXED).detail == "verified fixed: the gate holds" and world.card["services"] == ["orion-hub:recreate"]
    assert [c[-1] for c in world.commands if c[0] == "python3"] == ["services/orion-hub/docker-compose.yml"]


def test_proof_from_the_old_container_is_tried_again(world):
    running(world)
    world.evidence = {"act_live_row_1": {"at": MERGED + 8 * M, "text": ""}}  # pulled at 5, running at 10
    said = verdict(world, "EVIDENCE: act:act_live_row_1\nFIXED_CONFIRMED: ok")
    assert said.detail.startswith("not deployed (attempt 1): it said fixed, but the evidence is older")
    assert world.last()[1]["cause"] == "evidence_before_deploy"


def test_the_turns_own_record_must_be_stored_before_a_yes_is_judged(world):
    running(world)
    replied(world, FIXED)
    world.traces = []
    desk = world.intentions()
    go(desk.deliver(deliver()))
    assert go(desk.deliver(deliver())).status == "not_ready" and world.last()[0] == "verify_taken"


@pytest.mark.parametrize("turn, stored", [(None, []), ("turn-9", [{"correlation_id": "turn-1", "receipts": "[]"}])])
def test_a_record_of_another_turn_is_not_this_turns_record(world, turn, stored):
    running(world)
    replied(world, FIXED, turn=turn)
    world.traces = stored
    desk = world.intentions()
    go(desk.deliver(deliver()))
    assert go(desk.deliver(deliver())).status == "not_ready"


def test_a_yes_whose_row_was_lost_is_stored_with_the_verdict(world):
    running(world)
    world.rows = [r for r in world.rows if r["verdict"] != "verify_taken"]
    replied(world, FIXED)
    world.run["carry"] = {"prime_act_id": ACT}
    desk = world.intentions()
    go(desk.deliver(deliver()))
    go(desk.deliver(deliver()))
    assert world.verdicts()[-2:] == ["verify_taken", "verified_fixed"]
    assert [r["payload"]["act_id"] for r in world.rows[-2:]] == [ACT, ACT]


def test_a_late_reply_does_not_change_how_the_attempt_ended(world):
    running(world)
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    world.client().post("/api/chores/letter/lived", json={"verb": "verify_ended", "day": DAY, "ref": ref()})
    assert verdict(world, FIXED).detail.startswith("unclear: ") and "verified_fixed" not in world.verdicts()


def test_a_reply_after_the_check_expired_is_told_and_changes_nothing(world):
    running(world)
    world.now = MERGED + timedelta(days=16)
    world.status()
    assert world.last()[0] == "unverified_expired"
    ended = {"verb": "verify_ended", "day": DAY, "ref": ref()}
    assert world.client().post("/api/chores/letter/lived", json=ended).json() == {"stored": False, "ran": True}
    n = len(world.rows)
    assert verdict(world, FIXED).detail == "unclear: it answered after its 14 days" and len(world.rows) == n


def test_a_private_name_in_the_evidence_is_not_stored(world):
    running(world)
    said = verdict(world, "EVIDENCE: dig open Zebulon\nFIXED_CONFIRMED: ok", commands=["python -P -m orion.dig open Zebulon"])
    assert said.detail == "verified fixed: ok" and "ebulon" not in json.dumps(world.rows, default=str)


def test_still_broken_is_told_and_ends_it_without_a_second_pull_request(world):
    running(world)
    assert verdict(world, "STILL_BROKEN: Zebulon sees the old error").detail == "still broken: [a private name] sees the old error"
    assert world.status()["verify"] is None and len(world.kicked) == 1 and "ebulon" not in json.dumps(world.rows, default=str)


def test_a_failed_run_never_passes_its_error_text_on(world):
    running(world)
    world.run = {"status": "failed", "error": "Zebulon said no"}
    assert go(world.intentions().deliver(deliver())).detail == "the run ended failed"


OTHER_COMMAND = {"url": "python -P -m orion.dig acts --last 5", "result_chars": 9}


@pytest.mark.parametrize("receipts, cause", [
    ([{"url": PSQL}], "evidence_no_length"),                         # an older governor: it ran, and nothing holds a length
    ([{"url": PSQL}, OTHER_COMMAND], "evidence_not_whole"),          # it shared its call
    ([{"url": PSQL, "result_chars": 40, "result_error_lines": 1}], "evidence_not_whole"),
    ([{"url": "https://example.org/a", "content_chars": 900}], "evidence_no_receipt"),  # it never ran: no length is no excuse
    ([], "evidence_no_receipt"), (None, "receipts_missing")])
def test_a_command_that_ran_and_does_not_count_differs_from_one_that_never_ran(world, receipts, cause):
    running(world)
    replied(world, FIXED)
    world.traces = [{"correlation_id": "turn-9", "receipts": None if receipts is None else json.dumps(receipts)}]
    desk = world.intentions()
    go(desk.deliver(deliver()))
    assert go(desk.deliver(deliver())).detail.startswith("unclear: ")
    assert world.last()[1]["cause"] == cause


def test_a_check_the_harness_stopped_is_not_a_badly_ended_reply(world):
    running(world)
    replied(world, "[Cut short - not a finished answer.]\nI was reading")
    world.run["harness_steps"]["carry"]["cut_short"] = "timeout"
    desk = world.intentions()
    go(desk.deliver(deliver()))
    go(desk.deliver(deliver()))
    assert (world.last()[0], world.last()[1]["cause"]) == ("verify_unclear", "reply_cut_short")


@pytest.mark.parametrize("text, cause", [("I looked around.", "reply_malformed"), (FIXED, None), ("STILL_BROKEN: same error", None)])
def test_only_an_answer_that_did_not_stand_has_a_cause(world, text, cause):
    running(world)
    verdict(world, text)
    assert world.last()[1].get("cause") == cause


@pytest.mark.parametrize("events, let_go, cause", [
    (["run.resource_granted", "run.failed"], False, "run_failed"), (["run.resource_granted", "run.cancelled"], False, "run_cancelled"),
    (["run.resource_granted"], False, "reply_not_delivered"), (["run.resource_granted"], True, "let_go"), ([], True, "let_go"),
    ([], False, "no_record"), (["run.failed"], False, "run_failed"), (["run.waiting_resource"], False, "no_gpu")])
def test_a_check_that_left_no_reply_stores_why(world, events, let_go, cause):
    running(world)
    world.run_events = [{"event": e, "detail": None} for e in events]
    go(world.desk().verify.lived("verify_ended", ref(), let_go=let_go))
    assert world.last()[1]["cause"] == cause


@pytest.mark.parametrize("events, answer, kind", [
    ([], {"stored": True, "ran": False, "reason": "no record of the run"}, "verify_never_ran"),
    ([{"event": "run.economy_held", "detail": json.dumps({"reason": "Zebulon"})}],
     {"stored": True, "ran": False, "reason": "held by the body economy ([a private name])"}, "verify_never_ran"),
    ([{"event": "run.resource_granted", "detail": None}], {"stored": False, "ran": True}, "verify_unclear")])
def test_a_run_that_ended_without_an_answer_says_whether_it_ran(world, events, answer, kind):
    running(world)
    world.run_events = events
    body = {"verb": "verify_ended", "day": DAY, "ref": ref()}
    assert world.client().post("/api/chores/letter/lived", json=body).json() == answer
    assert world.last()[0] == kind
    n = len(world.rows)
    assert world.client().post("/api/chores/letter/lived", json=body).json() == answer and len(world.rows) == n


def test_a_check_juniper_was_told_about_says_so_when_no_answer_comes(world):
    running(world)
    body = {"verb": "verify_ended", "day": DAY, "ref": ref()}
    for _ in range(2):
        world.client().post("/api/chores/letter/lived", json=body)
    [told] = world.out.recorded
    assert told["session_id"] == SESSION and told["correlation_id"] == lv.end_correlation_id(PR, 1)
    assert f"PR #{PR}" in told["text"] and "ended without an answer: no record of the run" in told["text"]


def test_a_check_that_ran_out_of_days_is_told_once_and_only_if_it_was_ever_announced(world):
    waiting(world)
    world.now = MERGED + timedelta(days=14)
    world.status()
    assert world.last()[0] == "unverified_expired" and world.out.recorded == []


def test_the_last_word_is_not_left_at_not_deployed(world):
    running(world)
    assert verdict(world, "NOT_DEPLOYED: the old image runs").detail.startswith("not deployed")
    world.now = MERGED + timedelta(days=14)
    world.status()
    world.status()
    [told] = world.out.recorded
    assert "14 days passed and nothing confirmed it" in told["text"] and told["session_id"] == SESSION


def test_a_lost_reply_is_not_called_undelivered(world):
    running(world)
    world.run_events = [{"event": "run.resource_granted", "detail": None}]
    world.client().post("/api/chores/letter/lived", json={"verb": "verify_ended", "day": DAY, "ref": ref()})
    assert "Hub has no record of its reply" in world.out.recorded[0]["text"]


def test_a_refused_start_notice_gets_no_end_notice(world):
    world.out.sent, world.out.reason = False, "orion_passed"
    running(world)
    world.client().post("/api/chores/letter/lived", json={"verb": "verify_ended", "day": DAY, "ref": ref()})
    assert world.out.recorded == [] and world.last()[0] == "verify_never_ran"


@pytest.mark.parametrize("case", ["reply in the chat", "start not told", "chat down"])
def test_no_end_notice_when_it_would_be_wrong_and_a_miss_changes_nothing(world, case):
    running(world)
    if case == "reply in the chat":
        world.chat.add((order().correlation_id, SESSION))
    elif case == "start not told":
        world.redis.values.clear()
    else:
        async def down(**kw):
            raise ConnectionError("down")

        world.out.record_in_thread = down
    world.client().post("/api/chores/letter/lived", json={"verb": "verify_ended", "day": DAY, "ref": ref()})
    assert world.out.recorded == [] and world.last()[0] == "verify_never_ran"


# --- the deploy it waits for ----------------------------------------------------------------------


def waiting(world):
    world.status()
    for k, hours in ((1, 1), (2, 8), (3, 15)):
        world.add("verify_taken", k, MERGED + hours * H)
        world.add("not_deployed", k, MERGED + hours * H + timedelta(minutes=30))
    world.now = MERGED + 20 * H


def test_not_deployed_is_offered_again_six_hours_later(world):
    running(world)
    assert verdict(world, "NOT_DEPLOYED: the old image runs").detail == "not deployed (attempt 1): the old image runs"
    assert "cause" not in world.last()[1]  # the reply said it
    assert world.status()["verify"] is None
    world.now += 6 * H
    assert world.status()["verify"] == ref(2)


def test_a_new_build_of_a_touched_service_allows_one_more_try(world):
    waiting(world)
    world.built = world.created = MERGED + 18 * H
    assert world.status()["verify"] is None  # git and docker are asked behind the answer
    assert world.card["services"] == ["orion-hub"] and world.card["rearm_attempt"] == 4
    assert world.status()["verify"] == ref(4)
    world.session = "tonight"
    assert go(world.intentions().order(order(4))).route_target == "tonight"


@pytest.mark.parametrize("change", ["restart", "built before the last try", "in the queue", "not pulled", "files unread", "resolver failed"])
def test_anything_less_than_a_new_build_keeps_it_waiting(world, change):
    waiting(world)
    world.built = world.created = MERGED + 18 * H
    if change == "restart":
        world.built = world.created = MERGED - H
    elif change == "built before the last try":
        world.built = world.created = MERGED + 2 * H
    elif change == "in the queue":  # the last try waited for a GPU until after this deploy
        world.rows[-1]["payload"]["looked_at"] = (MERGED + 19 * H).isoformat()
    elif change == "not pulled":
        world.ancestor = 1
    elif change == "files unread":
        world.files = None
    else:
        usual = world.command

        async def broken(argv):
            return (2, "") if argv[0] == "python3" else await usual(argv)

        world.command = broken
    world.status()
    assert world.status()["verify"] is None and "rearm_attempt" not in world.card
    if change == "not pulled":
        assert {c[0] for c in world.commands} == {"git"}


def test_a_file_named_like_an_option_never_reaches_the_command(world):
    waiting(world)
    world.files = ["--exec", "orion/x.py"]
    world.status()
    [argv] = [c for c in world.commands if c[0] == "python3"]
    assert argv[-2:] == ["--paths", "orion/x.py"]


def test_a_fix_no_service_is_built_for_gets_one_more_try_only(world):
    waiting(world)
    world.touched = ""
    world.status()
    assert world.status()["verify"] == ref(4)
    world.add("verify_taken", 4, world.now)
    world.add("not_deployed", 4, world.now + H)
    world.now += 2 * H
    world.status()
    assert world.status()["verify"] is None


def test_fourteen_days_without_a_yes_end_it_once(world):
    waiting(world)
    world.now = MERGED + timedelta(days=14)
    world.status()
    assert world.last()[0] == "unverified_expired" and world.status()["verify"] is None
    assert world.verdicts().count("unverified_expired") == 1


# --- Curiosity ------------------------------------------------------------------------------------


def confirmed(world, **more):
    world.status()
    world.add("verified_fixed", 1, NOW, reason="ok", evidence="dig acts", act_id=ACT, **more)


@pytest.mark.parametrize("error, tries", [
    (FocusRefused(f"{QUEUED_EARLIER} expired"), 1), (FocusRefused(f"{PENDING_KEPT} (pending: 'x')"), 2),
    (FocusRefused(f"{JUNIPER_PROTECTED} (pending: 'x')"), 2), (ConnectionError("down"), 2)])
def test_a_taken_slot_and_a_down_store_are_asked_again_and_an_earlier_queue_is_not(world, error, tries):
    confirmed(world)
    world.focus_error = error
    world.status()
    world.status()
    assert len(world.focus) == tries
    world.focus_error = None
    world.status()
    world.status()
    assert len(world.focus) == (tries if tries == 1 else tries + 1)


def test_a_note_that_never_found_a_free_slot_is_given_up_after_two_days(world, caplog):
    confirmed(world)
    world.focus_error = FocusRefused(PENDING_KEPT)
    world.status()
    world.now += timedelta(hours=49)
    with caplog.at_level("WARNING", "orion-hub.letter_verify"):
        world.status()
        world.status()
    assert len(world.focus) == 1 and caplog.text.count("letter_verify_curiosity_untold") == 1


def test_an_act_that_is_not_stored_is_not_named_and_old_news_is_not_told(world):
    confirmed(world)
    world.acts = set()
    world.status()
    assert world.focus[0]["refs"] == []
    world.redis.values.clear()
    world.now += timedelta(hours=49)
    world.status()
    assert len(world.focus) == 1


def test_docker_times_read_back():
    assert docker_time("2026-12-23T07:56:14.14734371Z").microsecond == 147343
    assert docker_time("2026-12-23T07:56:14.5+01:00").hour == 7 and docker_time("") is None


def test_a_piped_query_is_tried_once_more_and_the_order_says_why(world):
    running(world)
    replied(world, FIXED)
    receipts = json.loads(world.traces[0]["receipts"])
    del receipts[0]["result_chars"]  # what the harness stores for a query with | head
    world.traces[0]["receipts"] = json.dumps([*receipts, {"url": "ls", "result_chars": 3}])
    desk = world.intentions()
    go(desk.deliver(deliver()))
    assert go(desk.deliver(deliver())).detail.startswith("unclear: ") and world.last()[1]["cause"] == "evidence_not_whole"
    assert world.status()["verify"] is None and world.focus == []
    world.now += 7 * H
    assert world.status()["verify"] == ref(2)
    world.run = None
    assert go(world.intentions().order(order(2))).status == "submitted"
    assert "The last try could not be counted: it said fixed, but the command it named ran" in world.kicked[-1].brief.prompt
    assert verdict(world, FIXED, k=2).detail == "verified fixed: the gate holds"


def test_a_badly_written_yes_gets_no_second_try_where_no_yes_can_count(world):
    running(world)
    world.touched, world.files = "", ["orion/bus/channels.yaml"]
    assert verdict(world, "FIXED_CONFIRMED: ok").detail == "unclear: it said fixed, but no service is known to run the files it changed"
    world.now += 7 * H
    assert world.last()[1]["cause"] == "no_known_service" and world.status()["verify"] is None
