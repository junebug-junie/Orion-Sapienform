"""The projects organ reads the now and records cites (Swing B slice 2)."""

from __future__ import annotations

from unittest.mock import MagicMock

from orion.dig.project_now import NOW_ORGAN, project_cites, read_project_now


class FakeHttp:
    def __init__(self, items, status=200):
        self.items, self.status, self.posts = items, status, []

    def get(self, url, params=None, timeout=None):
        self.got = (url, params)
        return MagicMock(status_code=self.status, json=lambda: {"shown_id": "s1", "items": self.items})

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        return MagicMock(status_code=200)


ITEMS = [
    {"event_id": "chat_turn:1", "source_kind": "chat_turn", "related_refs": ["project:proj_aaaaaaaaaaaa"]},
    {"event_id": "reverie_question:2", "source_kind": "reverie_question", "related_refs": []},
    {"event_id": "chat_turn:3", "source_kind": "chat_turn", "held_refs": ["project:proj_aaaaaaaaaaaa"]},
]


def test_project_cites_keep_only_items_about_this_project():
    assert project_cites(ITEMS, "proj_aaaaaaaaaaaa") == ["chat_turn:1", "chat_turn:3"]
    assert project_cites(ITEMS, "proj_bbbbbbbbbbbb") == []


def test_the_read_asks_for_the_project_and_closes_with_its_cites():
    http = FakeHttp(ITEMS)
    out = read_project_now("http://dr:8121/", project_id="proj_aaaaaaaaaaaa", step_ref="corr-1", http=http)
    assert http.got == ("http://dr:8121/temporal-self/now",
                        {"organ": NOW_ORGAN, "run_ref": "correlation:corr-1",
                         "held": "project:proj_aaaaaaaaaaaa"})
    assert http.posts == [("http://dr:8121/temporal-self/now/use",
                           {"shown_id": "s1", "citing_ref": "correlation:corr-1",
                            "cites": ["chat_turn:1", "chat_turn:3"]})]
    assert out["cites"] == ["chat_turn:1", "chat_turn:3"] and out["items"] == 3
    assert out["lived"] == ["chat_turn:1", "chat_turn:3"]


def test_a_step_about_nothing_shown_still_closes_the_read():
    http = FakeHttp(ITEMS)
    out = read_project_now("http://dr:8121", project_id="proj_bbbbbbbbbbbb", step_ref="step_x", http=http)
    assert out["cites"] == [] and http.posts[0][1]["cites"] == []


def test_an_unreadable_now_posts_nothing():
    http = FakeHttp(ITEMS, status=503)
    assert read_project_now("http://dr:8121", project_id="proj_aaaaaaaaaaaa", step_ref="s", http=http) is None
    assert http.posts == []
    assert read_project_now("", project_id="proj_aaaaaaaaaaaa", step_ref="s", http=http) is None
    assert read_project_now("http://dr:8121", project_id="", step_ref="s", http=http) is None
