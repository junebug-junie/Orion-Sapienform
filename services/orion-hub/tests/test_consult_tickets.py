"""Juniper's answer -> one GitHub issue: the whole life of it, with GitHub faked at the HTTP layer and
the store faked with the SQL's rules (the SQL itself: test_consult_ticket_store_sql.py)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import httpx
import pytest

from orion.memory.mesh_edge import MeshEdgeGuard, MeshEdgeUnavailable
from orion.privacy.personal_terms import _h
from scripts import consult_tickets as ct

NOW = datetime(2026, 12, 17, 20, 0, tzinfo=timezone.utc)
CID = "abcdef012345"
PRIVATE = "Juniper keeps a small blue notebook beside the kitchen window."


def row(**over):
    brief = {
        "why_it_matters": "Journal runs stopped.",
        "checked": [{"claim": "PROOF-CLAIM", "proof": "camera saw 3 people"}],
        "disagreement": "none", "orion_position": "ORION-POSITION", "claude_position": None,
        "impact": {"what_changes": "Journal runs again.", "number_to_watch": "rows/day", "how_we_see_it": "dig journal"},
        "cost": {"doing_the_work": {"unknown_reason": "not measured"}, "doing_nothing": {"unknown_reason": "x"}},
        "recommendation": "Release the lease.", "question_for_juniper": "Should we release the lease?",
        "work_if_yes": {"needed": True, "what": "Release the lease when a run ends. Add a test."},
    }
    brief.update(over.pop("brief", {}))
    out = dict(consult_id=CID, question="q", ending="agreed_proposal", brief_json=brief, decision=None,
               decision_reason=None, decided_at=None, discussion_at=None, discussion_note=None, ticket_state=None,
               ticket_url=None, ticket_error=None, ticket_attempts=0, ticket_tried_at=None)
    out.update(over)
    return out


class Store:
    def __init__(self, r):
        self.r = r

    def answer(self, decision, reason=None):
        self.r.update(decision=decision, decision_reason=reason, decided_at=NOW, ticket_attempts=0)
        if self.r["ticket_state"] != "filing":
            self.r["ticket_state"] = "waiting" if decision == "yes" or self.r["ticket_state"] else None

    def discuss(self, note=None):
        self.r.update(discussion_at=NOW, discussion_note=note, ticket_state="waiting")

    async def claim(self, pool, cid):
        if self.r["ticket_state"] not in ("waiting", "failed"):
            return None
        self.r["ticket_attempts"] += 1
        self.r.update(ticket_state="filing", ticket_tried_at=self.r["ticket_attempts"])
        return dict(self.r)

    async def finish(self, pool, claimed, *, state, url, error, final=False):
        self.final = final
        self.r["ticket_state"] = state if self.r["decision"] == claimed["decision"] else "waiting"
        self.r["ticket_url"] = url or self.r["ticket_url"]
        self.r["ticket_error"] = error
        return self.r["ticket_state"]


class GitHub:
    """Issues kept in memory. ``before`` runs first on each request and may raise or answer."""

    def __init__(self):
        self.issues, self.calls = [], []
        self.before = None
        self.lose_reply = False

    def __call__(self, request):
        self.calls.append(request.method)
        if self.before:
            early = self.before(request)
            if early is not None:
                return early
        tail = request.url.path.split("/issues", 1)[1]
        if request.method == "GET" and not tail:
            return httpx.Response(200, json=self.issues)
        if request.method == "POST":
            n = len(self.issues) + 1
            body = json.loads(request.content)
            self.issues.append({**body, "number": n, "state": "open", "html_url": f"https://github.com/o/r/issues/{n}",
                                "labels": [{"name": x} for x in body["labels"]]})
            if self.lose_reply:
                self.lose_reply = False
                raise httpx.ReadTimeout("lost")
            return httpx.Response(201, json=self.issues[-1])
        issue = self.issues[int(tail.strip("/")) - 1]
        if issue.get("gone"):
            return httpx.Response(issue["gone"], json={})
        if request.method == "PATCH":
            change = json.loads(request.content)
            change["labels"] = [{"name": x} for x in change["labels"]]
            issue.update(change)
        return httpx.Response(200, json=issue)

    def labels(self, i=0):
        return sorted(x["name"] for x in self.issues[i]["labels"])


@pytest.fixture()
def world(monkeypatch):
    def make(r, *, guard=lambda: MeshEdgeGuard.from_texts([("page:juniper", PRIVATE)]),
             hashes=lambda: {_h("zorblax")}, token="tok"):
        store, gh = Store(r), GitHub()
        monkeypatch.setattr(ct, "claim", store.claim)
        monkeypatch.setattr(ct, "finish", store.finish)
        issues = ct.GitHubIssues("o/r", token_provider=lambda: token, transport=httpx.MockTransport(gh))
        return store, gh, ct.ConsultTicketFiler(issues, hashes_loader=hashes, guard_loader=guard)
    return make


@pytest.mark.asyncio
async def test_a_yes_files_one_issue_with_the_proposal_and_not_the_private_parts(world):
    store, gh, filer = world(row())
    store.answer("yes")
    await filer.file(None, CID)
    await filer.file(None, CID)  # a second click
    assert len(gh.issues) == 1 and store.r["ticket_state"] == "filed"
    assert store.r["ticket_url"] == "https://github.com/o/r/issues/1"
    issue = gh.issues[0]
    assert issue["title"] == "Juniper said yes: Release the lease when a run ends."
    assert gh.labels() == ["follow-up"]
    assert "Release the lease." in issue["body"] and CID in issue["body"]
    for private in ("PROOF-CLAIM", "camera saw", "ORION-POSITION"):
        assert private not in issue["body"]


@pytest.mark.asyncio
async def test_a_yes_that_leaves_things_alone_files_nothing(world):
    store, gh, filer = world(row(brief={"work_if_yes": {"needed": False, "what": "The rule stays."}}))
    store.answer("yes")
    await filer.file(None, CID)
    assert store.r["ticket_state"] == "nothing_to_file" and gh.calls == []


@pytest.mark.asyncio
async def test_an_older_brief_without_work_if_yes_still_files(world):
    store, gh, filer = world(row(brief={"work_if_yes": None}))
    store.answer("yes")
    await filer.file(None, CID)
    assert gh.issues[0]["title"] == "Juniper said yes: Release the lease."


@pytest.mark.asyncio
async def test_a_plain_no_never_reaches_github(world):
    store, gh, filer = world(row())
    store.answer("no")
    await filer.file(None, CID)
    assert gh.calls == [] and store.r["ticket_state"] is None


@pytest.mark.asyncio
async def test_discussion_files_a_flagged_issue_and_a_later_yes_updates_it(world):
    store, gh, filer = world(row())
    store.discuss("Is the test lane enough?")
    await filer.file(None, CID)
    assert gh.labels() == ["design", "needs-juniper"]
    assert gh.issues[0]["title"] == "Needs discussion: Should we release the lease?"
    assert "Is the test lane enough?" in gh.issues[0]["body"]
    gh.issues[0]["body"] += "\nedited by a person"
    gh.issues[0]["labels"].append({"name": "area:hub"})
    store.answer("yes")
    await filer.file(None, CID)
    assert len(gh.issues) == 1 and gh.labels() == ["area:hub", "follow-up"]
    assert gh.issues[0]["title"].startswith("Juniper said yes: ") and gh.issues[0]["state"] == "open"
    assert "edited by a person" in gh.issues[0]["body"] and "ready to be worked on" in gh.issues[0]["body"]
    assert "Do not build it yet" not in gh.issues[0]["body"], "the top must not contradict her yes"
    assert "has answered since" in gh.issues[0]["body"].split("**The question.**")[0]


@pytest.mark.asyncio
async def test_a_no_after_discussion_closes_the_issue_without_her_reason(world):
    store, gh, filer = world(row())
    store.discuss()
    await filer.file(None, CID)
    store.answer("no_because", "PRIVATE-REASON")
    await filer.file(None, CID)
    assert gh.issues[0]["state"] == "closed" and gh.issues[0]["state_reason"] == "not_planned"
    assert "PRIVATE-REASON" not in gh.issues[0]["body"]


@pytest.mark.asyncio
async def test_a_lost_reply_is_retried_without_a_second_issue(world):
    store, gh, filer = world(row())
    gh.lose_reply = True
    store.answer("yes")
    await filer.file(None, CID)
    assert store.r["ticket_state"] == "failed" and "could not be reached" in store.r["ticket_error"]
    assert store.r["decision"] == "yes"
    await filer.file(None, CID)
    assert len(gh.issues) == 1 and store.r["ticket_state"] == "filed" and store.r["ticket_error"] is None
    assert gh.issues[0]["body"].count("orion-consult-answer") == 1


@pytest.mark.asyncio
async def test_a_yes_during_the_discussion_filing_ends_on_one_updated_issue(world):
    store, gh, filer = world(row())
    store.discuss()

    def press_yes(request):
        if request.method == "POST":
            store.answer("yes")

    gh.before = press_yes
    await filer.file(None, CID)
    assert len(gh.issues) == 1 and store.r["ticket_state"] == "filed"
    assert "ready to be worked on" in gh.issues[0]["body"]


@pytest.mark.asyncio
async def test_private_names_memory_and_mentions_never_reach_the_public_issue(world):
    store, gh, filer = world(row(brief={"why_it_matters": f"Zorblax asked @someone. {PRIVATE} The rest is fine.",
                                        "work_if_yes": {"needed": True, "what": PRIVATE}}))
    store.answer("yes")
    await filer.file(None, CID)
    text = gh.issues[0]["title"] + gh.issues[0]["body"]
    assert "orblax" not in text and "notebook" not in text and "@someone" not in text
    assert "private" not in text and "withheld" not in text, "the hole must not say what kind of text stood there"
    assert ct.words.LEFT_OUT in text
    assert "The rest is fine." in text
    assert gh.issues[0]["title"] == f"Juniper said yes: consult {CID}"


@pytest.mark.asyncio
async def test_a_person_orion_knows_is_left_out_of_the_ticket_though_no_list_names_them(world):
    from orion.privacy.public_text import name_hashes

    guard = MeshEdgeGuard()
    guard.names = name_hashes(["Quillon"])
    store, gh, filer = world(row(brief={"why_it_matters": "Quillon came by. The rest is fine."}), guard=lambda: guard)
    store.answer("yes")
    await filer.file(None, CID)
    assert "Quillon" not in gh.issues[0]["body"] and "The rest is fine." in gh.issues[0]["body"]


@pytest.mark.asyncio
async def test_a_private_sentence_that_holds_a_listed_name_is_still_withheld(world):
    # The name used to be replaced first, and the sentence then no longer matched the stored one.
    # A short one: in a long one, eight words in a row without the name would still give it away.
    private = "Zorblax, health: takes new medicine every night"
    store, gh, filer = world(row(brief={"why_it_matters": f"{private}. The rest is fine."}),
                             guard=lambda: MeshEdgeGuard.from_texts([("person_fact:1", private)]))
    store.answer("yes")
    await filer.file(None, CID)
    body = gh.issues[0]["body"]
    assert "medicine" not in body and "orblax" not in body and "The rest is fine." in body


@pytest.mark.parametrize("lead", range(40, 125, 4))
@pytest.mark.parametrize("asked", ["yes", "discussion"])
@pytest.mark.asyncio
async def test_cutting_the_title_never_publishes_a_piece_of_private_text(world, asked, lead):
    """The title is cut to 120 characters. Wherever the cut falls, no piece of the private sentence or
    of a listed name may stay: a piece is something neither check knows."""
    lead_in = ("Build a small evening reminder job that reads the house calendar and waits for quiet hours first " * 2)[:lead]
    for private, pieces in ((PRIVATE, ("Juniper keeps", "blue note")), ("Zorblax agrees with all of it.", ("Zor",))):
        text = f"{lead_in}, {private}"
        store, gh, filer = world(row(brief={"work_if_yes": {"needed": True, "what": text}, "question_for_juniper": text}))
        store.answer("yes") if asked == "yes" else store.discuss()
        await filer.file(None, CID)
        assert store.r["ticket_state"] == "filed"
        assert not [p for p in pieces if p in gh.issues[0]["title"]], gh.issues[0]["title"]


def test_text_that_turns_private_only_after_redaction_is_refused():
    class Guard:
        def redact_public(self, text):
            return text, []

        def public_hits(self, text):
            return ["hit"] if ct.words.LEFT_OUT in text else []

    with pytest.raises(ct.words.TicketRefused):
        ct.words.scrub("Zorblax slept", hashes={_h("zorblax")}, guard=Guard())


@pytest.mark.parametrize("code,headers,body,final,words", [
    (401, {}, {}, True, "token may not"),
    (404, {}, {}, True, "token may not"),
    (422, {}, {}, True, "does not accept"),
    (403, {"x-ratelimit-remaining": "0"}, {}, False, "slow down"),
    (403, {}, {"message": "You have exceeded a secondary rate limit"}, False, "slow down"),
    (403, {}, {"message": "You have triggered an abuse detection mechanism"}, False, "slow down"),
    (301, {}, {"message": "Moved Permanently"}, True, "the repo has moved"),
    (429, {}, {}, False, "slow down"),
    (502, {}, {}, False, "had an error"),
])
@pytest.mark.asyncio
async def test_a_token_gap_reads_differently_from_a_blip(world, code, headers, body, final, words):
    store, gh, filer = world(row())
    gh.before = lambda request: httpx.Response(code, headers=headers, json=body)
    store.answer("yes")
    await filer.file(None, CID)
    assert store.r["ticket_state"] == "failed" and store.final is final and words in store.r["ticket_error"]


@pytest.mark.asyncio
async def test_hubs_opening_line_survives_redaction_so_a_later_yes_can_replace_it(world):
    # Orion's memory can hold a sentence like Hub's own line. Withholding it used to leave
    # "Do not build it yet" on the ticket after her yes.
    r = row()
    store, gh, filer = world(r, guard=lambda: MeshEdgeGuard.from_texts([("page:x", PRIVATE), ("memory:1",
                             "Juniper wants to discuss this before she answers (2026-12-17).")]))
    store.discuss(PRIVATE)
    await filer.file(None, CID)
    body = gh.issues[0]["body"]
    assert "Do not build it yet" in body and "notebook" not in body and ct.words.marker(CID) in body
    store.answer("yes")
    await filer.file(None, CID)
    assert "Do not build it yet" not in gh.issues[0]["body"] and "has answered since" in gh.issues[0]["body"]


@pytest.mark.parametrize("decision,made", [("yes", 2), ("no", 1)])
@pytest.mark.asyncio
async def test_a_deleted_discussion_ticket_is_replaced_for_a_yes_only(world, decision, made):
    store, gh, filer = world(row())
    store.discuss()
    await filer.file(None, CID)
    gh.issues[0].update(gone=410, body="")
    store.answer(decision)
    gh.lose_reply = decision == "yes"  # and a lost reply still does not make a third
    await filer.file(None, CID)
    await filer.file(None, CID)
    assert len(gh.issues) == made
    assert store.r["ticket_state"] == ("filed" if decision == "yes" else "nothing_to_file")


@pytest.mark.asyncio
async def test_a_moved_ticket_is_never_patched_by_its_old_number(world):
    store, gh, filer = world(row())
    store.discuss()
    await filer.file(None, CID)
    gh.issues[0]["gone"] = 301
    store.answer("yes")
    await filer.file(None, CID)
    assert "moved to another repo" in store.r["ticket_error"] and "PATCH" not in gh.calls and len(gh.issues) == 1


@pytest.mark.asyncio
async def test_a_yes_after_a_lost_discussion_reply_finds_that_ticket(world):
    # Her answer starts the tries over, so "first try" alone cannot decide whether to look.
    store, gh, filer = world(row())
    gh.lose_reply = True
    store.discuss()
    await filer.file(None, CID)
    store.answer("yes")
    await filer.file(None, CID)
    assert len(gh.issues) == 1 and gh.labels() == ["follow-up"]


@pytest.mark.asyncio
async def test_after_an_error_the_next_try_waits_for_the_tick(world):
    # Her yes lands during a try whose reply is lost. Looking again at once could miss the issue.
    store, gh, filer = world(row())
    gh.lose_reply = True
    store.discuss()
    gh.before = lambda request: store.answer("yes") if request.method == "POST" else None
    await filer.file(None, CID)
    assert gh.calls == ["POST"] and store.r["ticket_state"] == "waiting"
    await filer.file(None, CID)
    assert len(gh.issues) == 1 and store.r["ticket_state"] == "filed" and gh.labels() == ["follow-up"]


@pytest.mark.asyncio
async def test_the_search_stops_at_the_first_page_older_than_her_answer():
    pages = []

    def busy_repo(request):
        pages.append(request.url.params["page"])
        return httpx.Response(200, json=[{"body": "", "created_at": "2020-01-01T00:00:00Z"}] * ct.PAGE)

    issues = ct.GitHubIssues("o/r", token_provider=lambda: "t", transport=httpx.MockTransport(busy_repo))
    assert await issues.find("x", since=NOW) is None and pages == ["1"]


@pytest.mark.parametrize("broken", ["guard", "hashes"])
@pytest.mark.asyncio
async def test_a_privacy_check_that_cannot_load_posts_nothing(world, broken):
    def down():
        raise MeshEdgeUnavailable("no db")

    store, gh, filer = world(row(), **{broken: down})
    store.answer("yes")
    await filer.file(None, CID)
    assert gh.calls == [] and store.r["ticket_state"] == "failed" and "nothing was posted" in store.r["ticket_error"]


@pytest.mark.asyncio
async def test_refusals_are_named_and_keep_her_answer(world):
    store, gh, filer = world(row())
    gh.before = lambda request: httpx.Response(403, json={})
    store.answer("yes")
    await filer.file(None, CID)
    assert "token may not do this (HTTP 403)" in store.r["ticket_error"] and store.r["decision"] == "yes"
    assert store.final, "a token that may not file is not tried twelve times"
    store, gh, filer = world(row(), token="")
    store.answer("yes")
    await filer.file(None, CID)
    assert store.r["ticket_error"] == "Hub has no GitHub token"


def test_the_real_names_list_leaves_hubs_own_words_and_a_plain_brief_whole():
    """The real list, not a stand-in. A word on it that Hub's tickets always use (her name, Orion's,
    "Claude", "consult") would hollow out every ticket; this goes red the day one is added."""
    from orion.memory.mesh_edge import MeshEdgeGuard

    checks = {"hashes": ct.load_personal_hashes(), "guard": MeshEdgeGuard()}
    for asked in ("yes", "discussion"):
        r = row(decision="yes" if asked == "yes" else None, decided_at=NOW, discussion_at=NOW,
                discussion_note="Is the test lane enough for Orion and Claude?")
        title, body, _ = ct.words.issue_for(r, clean=lambda text: ct.words.scrub(text, **checks))
        assert ct.words.LEFT_OUT not in title + body, asked
        assert title.endswith("Release the lease when a run ends.") or title.endswith("Should we release the lease?")


class _Pool:
    def __init__(self, rows):
        self.rows, self.sql = rows, []

    async def fetch(self, sql, *args):
        self.sql.append(sql)
        return self.rows


@pytest.mark.asyncio
async def test_the_preview_counts_what_each_ticket_would_leave_out_and_posts_nothing():
    calls = []
    issues = ct.GitHubIssues("o/r", token_provider=lambda: "t",
                             transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(500)))
    filer = ct.ConsultTicketFiler(issues, hashes_loader=lambda: {_h("zorblax")},
                                  guard_loader=lambda: MeshEdgeGuard.from_texts([("page:juniper", PRIVATE)]))
    leaky = row(brief={"work_if_yes": {"needed": True, "what": f"Ask Zorblax. {PRIVATE}"}})
    leaky["brief_json"] = json.dumps(leaky["brief_json"])  # as asyncpg hands back a json column
    pool = _Pool([leaky, row(consult_id="0123456789ab", brief={"work_if_yes": None})])
    got = await filer.preview(pool)
    assert calls == [] and pool.sql[0].startswith("SELECT ") and got["briefs"] == 2 and got["name_terms"] == 1
    first, old = got["consults"]
    assert first["yes"] == {"left_out": 2, "generic_title": True} and first["work_if_yes"] is True
    assert first["discussion"]["left_out"] == 2 and not first["discussion"]["generic_title"]
    assert old["work_if_yes"] is False and old["yes"]["left_out"] == 0
    assert got["with_text_left_out"] == 2 and got["generic_titles"] == 1 and got["refused"] == 0
    assert PRIVATE not in json.dumps(got) and "orblax" not in json.dumps(got), "counts only, never text"


def test_the_real_personal_terms_list_loads_and_hubs_image_carries_it():
    from pathlib import Path

    assert len(ct.load_personal_hashes()) >= 10
    docker = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text()
    assert "COPY config/privacy/personal_terms.sha256 /app/config/privacy/personal_terms.sha256" in docker


# --- the routes --------------------------------------------------------------------------------


@pytest.fixture()
def client(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from scripts import consult_routes as routes

    r, filed = row(status="brief_sent"), []

    async def get(pool, cid):
        return dict(r) if cid == CID else None

    async def decide(pool, cid, *, decision, reason):
        if r["decision"]:
            return None
        r.update(decision=decision, ticket_state="waiting" if decision == "yes" else None)
        return dict(r)

    async def discuss(pool, cid, *, note):
        if r["decision"] or r["discussion_at"]:
            return None
        r.update(discussion_at=NOW, discussion_note=note, ticket_state="waiting")
        return dict(r)

    def file_ticket_soon(pool, cid):
        filed.append(cid)

    async def ask_again(pool, cid):
        if cid != CID or not r["ticket_state"]:
            return None
        if r["ticket_state"] == "failed" and not r.get("tried_recently"):
            r["ticket_state"] = "waiting"
        return dict(r)

    for name, fn in (("get", get), ("decide", decide), ("discuss", discuss)):
        monkeypatch.setattr(routes.store, name, fn)
    monkeypatch.setattr(routes.tickets, "ask_again", ask_again)
    fake_main = ModuleType("scripts.main")
    fake_main.consult_loop = SimpleNamespace(file_ticket_soon=file_ticket_soon)
    import scripts

    monkeypatch.setitem(sys.modules, "scripts.main", fake_main)
    monkeypatch.setattr(scripts, "main", fake_main, raising=False)
    app = FastAPI()
    app.state.memory_pg_pool = object()
    app.include_router(routes.router)
    return TestClient(app), r, filed


def test_discussion_route_files_and_leaves_the_brief_open_for_a_yes(client):
    http, r, filed = client
    got = http.post(f"/api/consults/{CID}/discussion", json={"note": "  why? "})
    assert got.status_code == 200 and got.json()["consult"]["ticket_state"] == "waiting"
    assert r["discussion_note"] == "why?" and r["decision"] is None
    assert http.post(f"/api/consults/{CID}/discussion", json={}).status_code == 409
    assert http.post(f"/api/consults/{CID}/decision", json={"decision": "yes"}).status_code == 200
    assert filed == [CID, CID]


def test_ticket_route_refuses_when_no_ticket_was_asked_for(client):
    http, r, filed = client
    assert http.post(f"/api/consults/{CID}/ticket").status_code == 409
    assert http.post("/api/consults/nope/ticket").status_code == 409
    assert filed == []
    r["ticket_state"] = "failed"
    assert http.post(f"/api/consults/{CID}/ticket").status_code == 200 and filed == [CID]


def test_the_button_waits_10_minutes_after_the_last_try(client):
    """A try whose reply was lost may have saved a ticket GitHub does not list yet; a try now could file twice."""
    http, r, filed = client
    r.update(ticket_state="failed", tried_recently=True)
    got = http.post(f"/api/consults/{CID}/ticket")
    assert got.status_code == 409 and got.json()["detail"] == "tried_less_than_10_minutes_ago" and filed == []


def test_the_button_says_so_when_hub_has_no_filer_but_her_answer_is_still_saved(client, monkeypatch):
    import sys

    http, r, filed = client
    monkeypatch.setattr(sys.modules["scripts.main"], "consult_loop", None)
    assert http.post(f"/api/consults/{CID}/decision", json={"decision": "yes"}).status_code == 200
    assert r["decision"] == "yes" and r["ticket_state"] == "waiting" and filed == []
    assert http.post(f"/api/consults/{CID}/ticket").status_code == 503
