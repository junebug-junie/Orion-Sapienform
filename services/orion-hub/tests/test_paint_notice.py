"""A picture Orion asked for during a turn: the notice words, the cap, and the send.

No live SMTP and no live durable-runs. The loop is driven one tick at a time
against the in-memory notice table.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orion.schemas.reverie_visual_run import PAINT_PROMPT_MAX_CHARS
from scripts import paint_routes as routes
from scripts.paint_notice import (
    MAX_ASKS_PER_DENVER_DAY,
    build_email,
    chat_body,
    delivery_decision,
    denver_day,
    email_mark_action,
    email_subject,
    notice_lines,
    observe_terminal,
    paint_notification_id,
)
from scripts.paint_routes import MemoryPaintStore, PaintNoticeLoop, accept_paint

UTC = timezone.utc
PAGE_FIXTURE = Path(__file__).parent / "fixtures" / "painting_notice_chat.md"
# 06:00 UTC is still the previous Denver date. 08:00 UTC is the next Denver morning.
PREV_DENVER = datetime(2026, 12, 18, 6, 0, tzinfo=UTC)
TODAY = datetime(2026, 12, 18, 8, 0, tzinfo=UTC)
TURN = "turn-abc-1234-full"
RUN = "reverie-visual-asked-1"
SHA = "ab" * 32
NOW = datetime(2026, 12, 18, 18, 0, tzinfo=UTC)


def _notice(**over):
    run_id = over.pop("run_id", RUN)
    row = {
        "run_id": run_id,
        "turn_correlation_id": over.pop("turn_correlation_id", TURN),
        "clipped_prompt": "a blue stair",
        "notify_id": paint_notification_id(run_id),
        "created_at": TODAY,
        "file_sha256": None,
        "caption": None,
        "failure_reason": None,
        "session_id": None,
        "chat_sent_at": None,
        "email_attempted_at": None,
        "emailed_at": None,
        "run_ended_at": None,
    }
    row.update(over)
    return row


def _quote(**over):
    quote = {
        "has_chat_row": True,
        "prompt": "paint the stair",
        "response": "I queued a blue stair",
        "run_artifact_stored": False,
        "workflow": None,
        "session_id": "sess-1",
    }
    quote.update(over)
    return quote


def test_denver_day_boundary_used_by_the_cap():
    assert denver_day(PREV_DENVER).isoformat() == "2026-12-17"
    assert denver_day(TODAY).isoformat() == "2026-12-18"


def _lines(quote=None, **over):
    args = dict(turn_id=TURN, prompt="a blue stair", quote=quote or _quote(), decision="send", caption="blue glass",
                failure_reason=None, file_found=True, asked_at=datetime(2026, 12, 31, 8, 29, tzinfo=UTC))
    args.update(over)
    return notice_lines(**args)


def test_the_notice_is_orions_words_and_one_line_about_the_chat():
    assert _lines(_quote(prompt="good morning!")) == [
        "a blue stair",
        "Seen in the finished picture: blue glass",
        f'Orion asked for this painting during your "good morning!" chat, Dec 31, 1:29 AM. Turn {TURN}',
    ]


def test_nothing_is_cut_and_the_reply_is_not_repeated():
    """Live 2026-12-31: the notice pasted the whole turn like a transcript and cut Orion's reply at 2000 characters."""
    long = "x" * 5000
    text = "\n".join(_lines(_quote(prompt=long, response=long), prompt="p " * 400 + "end"))
    assert "p " * 400 + "end" in text
    assert "xx" not in text and "cut at" not in text
    assert "Juniper:" not in text and "Orion:" not in text and "file:" not in text
    assert "during your chat, Dec 31" in text


def test_a_failure_gives_its_name_and_never_the_raw_error():
    raw = "generation_failed:cannot open /mnt/x on http://10.0.0.1:8014"
    failed = _lines(caption=None, failure_reason=raw)
    assert failed[0] == "The painting failed: generation_failed (the error text is kept with the picture run)"
    assert failed[1] == "a blue stair" and "Seen in" not in "\n".join(failed)
    assert _lines(caption=None, failure_reason="retry_window_expired")[0] == "The painting failed: retry_window_expired"
    for prose in ("/mnt/x is gone", "disk is full on the big server", "Connection refused"):
        assert _lines(caption=None, failure_reason=prose)[0] == "The painting failed: an error (its text is kept with the picture run)"
    assert _lines(caption=None)[0] == "The painting failed: no picture"
    assert _lines(file_found=False)[0] == "The painting was made, but its file is missing."
    assert observe_terminal({"status": "failed", "error": raw}, NOW)["failure_reason"] == raw


def test_a_turn_with_no_chat_and_an_unfinished_turn_are_said():
    line = _lines(_quote(has_chat_row=False, prompt=None, response=None, workflow="curiosity"), decision="unfinished")[-1]
    assert "during a turn with no saved chat (curiosity), Dec 31" in line
    assert "That turn had not finished." in line and line.endswith(f"Turn {TURN}")


@pytest.mark.skipif(shutil.which("node") is None, reason="node renders the chat markdown")
def test_the_chat_renderer_shows_every_word_and_the_picture():
    """Run the Hub's own markdown library: raw, `<open>` vanished and a stray backtick ate the picture."""
    words = "1. a sign <open> & *bright* _low_ [door] `tick ~~gone~~ C:\\dir snake_case\n\n# not a heading\n\n- not a list"
    marked = Path(__file__).resolve().parents[1] / "static/js/vendor/marked-15.0.7.min.js"
    script = ("const {marked}=require(process.argv[1]);marked.setOptions({gfm:true,breaks:true});"
              "process.stdout.write(marked.parse(require('fs').readFileSync(0,'utf8')))")
    page = subprocess.run(["node", "-e", script, str(marked)], input=chat_body(words, SHA, "a sign `open <x> *y*"),
                          capture_output=True, text=True, check=True).stdout
    tags, shown = [], []
    reader = HTMLParser()
    reader.handle_starttag = lambda tag, attrs: tags.append((tag, dict(attrs).get("src")))
    reader.handle_data = shown.append
    reader.feed(page)
    reader.close()
    assert ("img", f"/api/chat/attachments/{SHA}") in tags and {tag for tag, _ in tags} <= {"p", "img", "br"}
    assert "".join(shown).split() == words.split()


def test_the_page_test_renders_the_real_message():
    """static/js/chat-markdown.test.js renders this file through marked and DOMPurify. It must stay what chat_body makes."""
    text = "\n\n".join(_lines(prompt="a sign <open> & *bright* [door] `tick", caption="a [red] sign `open <x>"))
    assert chat_body(text, SHA, "a [red] sign `open <x>") == PAGE_FIXTURE.read_text(encoding="utf-8")


def test_an_ordinary_sentence_is_stored_without_escapes():
    line = _lines(_quote(prompt="good morning!"))[-1]
    assert chat_body(line, None) == line


def test_the_picture_comes_first_and_its_caption_cannot_break_the_image():
    assert chat_body("words", SHA, "a [red]\ncar") == f"![a (red) car](/api/chat/attachments/{SHA})\n\nwords"
    assert chat_body("words", None, "a car") == "words"
    assert chat_body("words", SHA, "a sign reads `open").startswith("![a sign reads 'open](")
    page = build_email(run_id=RUN, turn_id=TURN, text="words", jpeg=b"j", caption='a "car"').body_html
    assert page.index("<img") < page.index("words") and 'alt="a &quot;car&quot;"' in page


def test_delivery_waits_until_the_quotes_or_two_hours_after_the_picture_ended():
    ended = NOW - timedelta(hours=1)
    assert delivery_decision(_quote(), now=NOW, run_ended_at=ended) == "send"
    assert delivery_decision({"run_artifact_stored": True}, now=NOW, run_ended_at=ended) == "send"
    quiet = {"prompt": "hi", "response": ""}
    assert delivery_decision(quiet, now=NOW, run_ended_at=ended) == "wait"
    assert delivery_decision(quiet, now=ended + timedelta(hours=2) - timedelta(seconds=1),
                             run_ended_at=ended) == "wait"
    assert delivery_decision(quiet, now=ended + timedelta(hours=2), run_ended_at=ended) == "unfinished"
    assert delivery_decision(quiet, now=NOW, run_ended_at=None) == "wait"


def test_email_mark_keeps_a_timeout_and_a_skip_and_clears_a_real_failure():
    assert email_mark_action("sent", None) == "stamp"
    assert email_mark_action("failed", "smtp down") == "clear"
    assert email_mark_action("failed", "smtp down", sends=2) == "keep"
    assert email_mark_action("failed", "request timed out") == "keep"
    assert email_mark_action("skipped", None) == "keep"
    assert email_mark_action(None, None) == "keep"


def test_observe_terminal_does_not_invent_a_failure_or_show_a_failed_file():
    assert observe_terminal({"status": "running"}, NOW) is None
    assert observe_terminal({"status": "waiting_resource"}, NOW) is None
    assert observe_terminal({"_missing": True}, NOW) is None
    seen = observe_terminal({
        "status": "completed",
        "reverie_visual": {"caption": "blue glass", "artifact_sha256": SHA,
                           "finished_at": "2026-12-18T18:00:00+00:00"},
    }, NOW)
    assert seen["caption"] == "blue glass" and seen["file_sha256"] == SHA and seen["failure_reason"] is None
    empty = observe_terminal({"status": "completed", "reverie_visual": {"caption": "  ", "artifact_sha256": SHA}}, NOW)
    assert empty["caption"] is None and empty["file_sha256"] is None and empty["failure_reason"] == "no picture"
    failed = observe_terminal({
        "status": "failed", "error": "diffusion down",
        "reverie_visual": {"caption": "not really", "artifact_sha256": SHA},
    }, NOW)
    assert failed["caption"] is None and failed["file_sha256"] is None
    assert failed["failure_reason"] == "diffusion down"
    # An empty caption retries until the admission deadline. The graph keeps
    # the stage reason (caption_empty) and the run status is failed, with the
    # sha still on the payload. The notice drops the sha and names that reason.
    deadline = observe_terminal({
        "status": "failed",
        "error": "retry_window_expired",
        "reverie_visual": {"reason": "caption_empty", "artifact_sha256": SHA, "caption": None},
    }, NOW)
    assert deadline["caption"] is None and deadline["file_sha256"] is None
    assert deadline["failure_reason"] == "caption_empty"
    assert _lines(caption=None, failure_reason=deadline["failure_reason"])[0] == "The painting failed: caption_empty"


def test_email_subject_and_attachment_only_when_there_is_a_jpeg():
    words = f"correlation id: {TURN}"
    plain = build_email(run_id=RUN, turn_id=TURN, text=words, jpeg=None)
    assert plain.title == email_subject(TURN) == f"Orion painted {TURN[:8]}"
    assert plain.correlation_id == TURN and plain.attachments is None
    with_file = build_email(run_id=RUN, turn_id=TURN, text=words, jpeg=b"jpeg-bytes")
    assert with_file.attachments[0].content_id == f"paint-{RUN[:24]}"
    assert with_file.notification_id == paint_notification_id(RUN)


def _submit(result=None):
    calls = []

    async def submit(req):
        calls.append(req)
        return result

    return calls, submit


def _run(coro):
    return asyncio.run(coro)


async def _fill(store, n, when, **over):
    for i in range(n):
        await store.insert(_notice(run_id=f"run-{i}", turn_correlation_id=f"turn-{i}", created_at=when, **over))


def test_one_ask_queues_and_a_second_call_in_the_turn_does_not_submit_again():
    async def go():
        store = MemoryPaintStore()
        calls, submit = _submit()
        first = await accept_paint(store, submit, turn_id=TURN, prompt="a blue stair", now=TODAY)
        second = await accept_paint(store, submit, turn_id=TURN, prompt="a different stair", now=TODAY)
        return first, second, calls, store

    first, second, calls, store = _run(go())
    assert first["status"] == "queued"
    assert first["turn_correlation_id"] == TURN
    assert first["prompt"] == "a blue stair"
    assert second["status"] == "already_queued" and second["run_id"] == first["run_id"]
    assert len(calls) == 1 and len(store.rows) == 1
    assert calls[0].correlation_id == TURN
    assert calls[0].brief.turn_paint.prompt == "a blue stair"
    assert calls[0].brief.visual_request.visual_baseline is None


def test_empty_prompt_and_a_blank_turn_submit_nothing():
    async def go():
        store = MemoryPaintStore()
        calls, submit = _submit()
        blank = await accept_paint(store, submit, turn_id="  ", prompt="a blue stair", now=TODAY)
        empty = await accept_paint(store, submit, turn_id=TURN, prompt="   ", now=TODAY)
        return blank, empty, calls, store

    blank, empty, calls, store = _run(go())
    assert blank["reason"] == "no_turn" and empty["reason"] == "empty_prompt"
    assert calls == [] and store.rows == {}


def test_a_long_prompt_is_painted_whole_and_one_past_the_limit_is_refused_not_cut():
    """Live 2026-12-19 and 12-31: both real asks were cut at 45 words, mid-phrase."""
    words = " ".join(f"w{i}" for i in range(100))

    async def go():
        store = MemoryPaintStore()
        calls, submit = _submit()
        body = await accept_paint(store, submit, turn_id=TURN, prompt=words, now=TODAY)
        over = await accept_paint(store, submit, turn_id="turn-2", prompt="x" * (PAINT_PROMPT_MAX_CHARS + 1), now=TODAY)
        return body, over, calls, store

    body, over, calls, store = _run(go())
    assert body["status"] == "queued" and body["prompt"] == words
    assert calls[0].brief.turn_paint.prompt == words
    assert (over["status"], over["reason"], over["length"]) == ("refused", "prompt_too_long", PAINT_PROMPT_MAX_CHARS + 1)
    assert len(calls) == 1 and len(store.rows) == 1


def test_the_seventh_denver_day_ask_is_refused_and_a_refusal_does_not_count():
    async def go():
        store = MemoryPaintStore()
        await _fill(store, MAX_ASKS_PER_DENVER_DAY, TODAY, failure_reason="no picture")
        calls, submit = _submit()
        refused = await accept_paint(store, submit, turn_id="turn-seventh", prompt="one more", now=TODAY)
        return refused, calls, len(store.rows)

    refused, calls, count = _run(go())
    assert refused["status"] == "refused" and refused["reason"] == "day_cap"
    assert refused["count"] == 6
    assert calls == [] and count == 6


def test_yesterdays_asks_do_not_count_against_today():
    async def go():
        store = MemoryPaintStore()
        await _fill(store, MAX_ASKS_PER_DENVER_DAY, PREV_DENVER)
        calls, submit = _submit()
        body = await accept_paint(store, submit, turn_id=TURN, prompt="a blue stair", now=TODAY)
        return body, calls, store

    body, calls, store = _run(go())
    assert body["status"] == "queued"
    assert len(calls) == 1 and len(store.rows) == 7


def test_a_refused_submit_is_not_inserted_and_a_conflict_without_a_row_is_already_queued():
    async def go():
        store = MemoryPaintStore()
        failed_calls, failed = _submit("http_500")
        refused = await accept_paint(store, failed, turn_id=TURN, prompt="a blue stair", now=TODAY)
        conflict_calls, conflict = _submit("http_409")
        already = await accept_paint(store, conflict, turn_id="turn-other", prompt="a red door", now=TODAY)
        return refused, already, failed_calls, conflict_calls, store

    refused, already, failed_calls, conflict_calls, store = _run(go())
    assert refused["reason"] == "not_accepted" and refused["detail"] == "http_500"
    assert already["status"] == "already_queued"
    assert already["run_id"] == conflict_calls[0].run_id
    assert list(store.rows) == [conflict_calls[0].run_id]
    assert store.rows[conflict_calls[0].run_id]["turn_correlation_id"] == "turn-other"
    assert len(failed_calls) == 1 and len(conflict_calls) == 1


def test_a_timeout_inserts_the_notice_when_the_run_is_already_there():
    async def go():
        store = MemoryPaintStore()
        calls, submit = _submit("unreachable:TimeoutError")
        seen = []

        async def lookup(run_id):
            seen.append(run_id)
            return {"status": "running", "run_id": run_id}

        body = await accept_paint(
            store, submit, turn_id=TURN, prompt="a blue stair", now=TODAY, lookup=lookup,
        )
        return body, store, seen, calls

    body, store, seen, calls = _run(go())
    assert body["status"] == "already_queued" and body["run_id"] == calls[0].run_id
    assert seen == [calls[0].run_id]
    assert list(store.rows) == [calls[0].run_id]


def test_a_timeout_with_no_run_does_not_insert():
    async def go():
        store = MemoryPaintStore()
        calls, submit = _submit("unreachable:TimeoutError")

        async def lookup(_run_id):
            return {"_missing": True}

        body = await accept_paint(
            store, submit, turn_id=TURN, prompt="a blue stair", now=TODAY, lookup=lookup,
        )
        return body, store, calls

    body, store, calls = _run(go())
    assert body["status"] == "refused" and body["detail"] == "unreachable:TimeoutError"
    assert store.rows == {} and len(calls) == 1


def test_the_day_cap_is_refused_before_submit_and_submit_holds_the_lock():
    async def go():
        store = MemoryPaintStore()
        held = []

        async def submit(req):
            held.append(store._tx)
            return None

        queued = await accept_paint(store, submit, turn_id=TURN, prompt="a blue stair", now=TODAY)
        await _fill(store, MAX_ASKS_PER_DENVER_DAY - 1, TODAY)
        refused = await accept_paint(
            store, submit, turn_id="turn-seventh", prompt="one more", now=TODAY,
        )
        return queued, refused, held, len(store.rows)

    queued, refused, held, count = _run(go())
    assert queued["status"] == "queued" and held == [True]
    assert refused["reason"] == "day_cap" and refused["count"] == MAX_ASKS_PER_DENVER_DAY
    assert count == MAX_ASKS_PER_DENVER_DAY


class _Notify:
    def __init__(self, status="sent", detail=None, raises=False):
        self.status, self.detail, self.raises = status, detail, raises
        self.sent = []

    def send(self, note):
        self.sent.append(note)
        if self.raises:
            raise TimeoutError("timed out")
        return SimpleNamespace(email_status=self.status, detail=self.detail)


def _loop(store, *, payload=None, notify=None, deliver=True, session="sess-1", file=True):
    chats = []

    async def fetch(_run_id):
        return payload

    async def deliver_chat(**kw):
        chats.append(kw)
        return deliver

    def load_file(_sha):
        if not file:
            return None
        return Path("/var/paint/pic.png"), b"\x89PNG\r\n"

    def attach(_data):
        return "c" * 64

    def transcode(_data):
        return b"jpeg-bytes"

    loop = PaintNoticeLoop(
        store, fetch=fetch, notify=notify, deliver_chat=deliver_chat,
        live_session=lambda: session, load_file=load_file, attach=attach, transcode=transcode,
        clock=lambda: NOW,
    )
    return loop, chats


def test_a_finished_picture_is_one_chat_and_one_email_with_the_same_words():
    async def go():
        store = MemoryPaintStore()
        await store.insert(_notice())
        store.turns[TURN] = _quote()
        notify = _Notify()
        loop, chats = _loop(store, payload={
            "status": "completed",
            "reverie_visual": {"caption": "blue glass", "artifact_sha256": SHA,
                               "finished_at": NOW.isoformat()},
        }, notify=notify)
        await loop.tick()
        await loop.tick()
        return store, notify, chats

    store, notify, chats = _run(go())
    row = store.rows[RUN]
    assert row["caption"] == "blue glass" and row["run_ended_at"] is not None
    assert len(notify.sent) == 1 and len(chats) == 1
    note = notify.sent[0]
    assert note.title == f"Orion painted {TURN[:8]}"
    assert note.correlation_id == TURN
    assert note.body_text.startswith("a blue stair\n\nSeen in the finished picture: blue glass\n\nOrion asked for this painting during your \"paint the stair\" chat")
    assert "Turn " + TURN in note.body_text and "I queued a blue stair" not in note.body_text
    assert chats[0]["text"].endswith(note.body_text)
    assert note.attachments and note.attachments[0].mime_type == "image/jpeg"
    assert chats[0]["correlation_id"] == str(paint_notification_id(RUN))
    assert chats[0]["correlation_id"] != TURN
    assert chats[0]["client_meta"]["source"] == "orion_paint"
    assert chats[0]["client_meta"]["turn_correlation_id"] == TURN
    assert chats[0]["text"].startswith("![blue glass](/api/chat/attachments/" + ("c" * 64) + ")")
    assert row["chat_sent_at"] == NOW and row["emailed_at"] == NOW


def test_a_copy_failure_says_the_picture_did_not_arrive_and_is_not_retried():
    async def go():
        store = MemoryPaintStore()
        await store.insert(_notice())
        store.turns[TURN] = _quote()
        notify = _Notify()
        loop, chats = _loop(store, payload={
            "status": "completed",
            "reverie_visual": {"caption": "blue glass", "artifact_sha256": SHA,
                               "finished_at": NOW.isoformat()},
        }, notify=notify)

        def boom(_data):
            raise OSError("disk")

        loop.attach = boom
        loop.transcode = boom
        await loop.tick()
        await loop.tick()
        return store, notify, chats

    store, notify, chats = _run(go())
    assert len(chats) == 1 and len(notify.sent) == 1
    assert "the picture did not arrive in this chat" in chats[0]["text"]
    assert "![" not in chats[0]["text"]
    assert "the picture did not arrive by email" in notify.sent[0].body_text
    assert notify.sent[0].attachments is None
    assert store.rows[RUN]["chat_sent_at"] == NOW and store.rows[RUN]["emailed_at"] == NOW


def test_a_failure_notice_has_no_picture_and_a_missed_chat_still_emails():
    async def go():
        store = MemoryPaintStore()
        await store.insert(_notice(failure_reason="no picture", run_ended_at=NOW, file_sha256=SHA))
        store.turns[TURN] = _quote()
        notify = _Notify()
        loop, chats = _loop(store, notify=notify, deliver=False)
        await loop.tick()
        return store, notify, chats

    store, notify, chats = _run(go())
    assert len(notify.sent) == 1 and notify.sent[0].attachments is None
    assert "The painting failed: no picture" in notify.sent[0].body_text
    assert "file:" not in notify.sent[0].body_text
    assert "![" not in chats[0]["text"]
    assert store.rows[RUN]["chat_sent_at"] is None
    assert store.rows[RUN]["emailed_at"] == NOW


def test_no_session_does_not_stamp_chat_and_still_emails():
    async def go():
        store = MemoryPaintStore()
        await store.insert(_notice(caption="blue glass", file_sha256=SHA, run_ended_at=NOW))
        store.turns[TURN] = _quote(session_id=None)
        notify = _Notify()
        loop, chats = _loop(store, notify=notify, session=None)
        await loop.tick()
        return store, notify, chats

    store, notify, chats = _run(go())
    assert chats == []
    assert store.rows[RUN]["chat_sent_at"] is None
    assert len(notify.sent) == 1 and store.rows[RUN]["emailed_at"] == NOW


def test_a_marked_email_is_not_sent_again_and_a_real_failure_is():
    async def go():
        store = MemoryPaintStore()
        await store.insert(_notice(
            caption="blue glass", file_sha256=SHA, run_ended_at=NOW, email_attempted_at=NOW,
        ))
        store.turns[TURN] = _quote()
        marked = _Notify()
        loop, _ = _loop(store, notify=marked)
        await loop.tick()
        store.rows[RUN]["email_attempted_at"] = None
        store.rows[RUN]["emailed_at"] = None
        store.rows[RUN]["chat_sent_at"] = NOW
        failed = _Notify(status="failed", detail="smtp down")
        loop.notify = failed
        await loop.tick()
        await loop.tick()
        await loop.tick()
        return marked, failed, store

    marked, failed, store = _run(go())
    assert marked.sent == []
    assert len(failed.sent) == 2
    assert store.rows[RUN]["email_attempted_at"] is not None
    assert store.rows[RUN]["email_sends"] == 2


def test_a_timeout_and_a_skip_keep_the_mark():
    async def go(status, detail, raises=False):
        store = MemoryPaintStore()
        await store.insert(_notice(caption="blue glass", run_ended_at=NOW, chat_sent_at=NOW))
        store.turns[TURN] = _quote()
        notify = _Notify(status=status, detail=detail, raises=raises)
        loop, _ = _loop(store, notify=notify, file=False)
        await loop.tick()
        await loop.tick()
        return len(notify.sent), store.rows[RUN]["email_attempted_at"], store.rows[RUN]["emailed_at"]

    assert _run(go("failed", "request timed out")) == (1, NOW, None)
    assert _run(go("skipped", None)) == (1, NOW, None)
    assert _run(go("sent", None, raises=True)) == (1, NOW, None)


def test_a_run_still_in_progress_or_missing_is_not_a_failure():
    async def go(payload):
        store = MemoryPaintStore()
        await store.insert(_notice(created_at=NOW - timedelta(hours=5)))
        store.turns[TURN] = _quote()
        notify = _Notify()
        loop, chats = _loop(store, payload=payload, notify=notify)
        await loop.tick()
        row = store.rows[RUN]
        return row["run_ended_at"], row["failure_reason"], notify.sent, chats

    for payload in ({"status": "running"}, {"status": "waiting_resource"}, {"_missing": True}):
        ended, reason, sent, chats = _run(go(payload))
        assert ended is None and reason is None and sent == [] and chats == []


def _client_from(app, host: str) -> TestClient:
    async def asgi(scope, receive, send):
        if scope.get("type") == "http":
            scope = dict(scope, client=(host, 50000))
        await app(scope, receive, send)

    return TestClient(asgi)


def test_a_caller_outside_docker_is_refused_and_submits_nothing(monkeypatch):
    calls = []
    monkeypatch.setattr(routes, "post_run", lambda *a, **k: calls.append(a))
    app = FastAPI()
    app.include_router(routes.router)
    app.state.memory_pg_pool = object()
    body = _client_from(app, "10.1.1.1").post(
        "/api/paint", json={"turn_id": TURN, "prompt": "a blue stair"},
    ).json()
    assert (body["status"], body["reason"], body["detail"]) == ("refused", "not_accepted", "caller")
    assert calls == []


def test_a_docker_caller_with_no_pool_is_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(routes, "post_run", lambda *a, **k: calls.append(a))
    app = FastAPI()
    app.include_router(routes.router)
    app.state.memory_pg_pool = None
    body = _client_from(app, "172.18.0.7").post(
        "/api/paint", json={"turn_id": TURN, "prompt": "a blue stair"},
    ).json()
    assert (body["status"], body["reason"], body["detail"]) == ("refused", "not_accepted", "no_pool")
    assert calls == []


def test_hub_starts_the_paint_loop_and_the_chat_kind_is_not_outreach():
    root = Path(__file__).resolve().parents[1]
    main = (root / "scripts/main.py").read_text()
    assert "include_router(paint_router)" in main
    assert "paint_notice_loop" in main
    app = (root / "static/js/app.js").read_text()
    start = app.index("d.kind === 'orion_paint'")
    end = app.index("d.type === 'draft_preview'", start)
    branch = app[start:end]
    assert "appendMessage('Orion'" in branch
    assert "unsolicited" not in branch


def test_the_notice_says_your_chat_only_for_her_words():
    assert _lines()[-1] == _lines(_quote(asker="Juniper"))[-1]
    assert "during a chat with someone at the car, " in _lines(_quote(asker="Someone at the car"))[-1]
    assert "in a chat where Orion spoke first, " in _lines(_quote(asker="Orion"))[-1]
    assert "your" not in _lines(_quote(asker="Orion"))[-1]
