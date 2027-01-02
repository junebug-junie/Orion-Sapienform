"""`paint` queues through Hub. It does not call diffusion, and it never prints queued on its own."""
from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from orion.dig.brief import DIG_BRIEF_LINE, MAX_BRIEF_CHARS
from orion.dig.paint import PaintError, cmd_paint

ENV = {"ORION_TURN_CORRELATION_ID": "turn-7-full", "ORION_DIG_HUB_URL": "http://hub.test:8080"}
PAINT_SENTENCE = (
    'To paint from this turn: `orion.dig paint "<prompt>"`. It queues. '
    "The picture comes back in this chat and by email, with this turn's id."
)
PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 20
SHA = "ab" * 32


WIKI_SENTENCE = (
    "Lasting pages you write for yourself: `orion.dig wiki`, then `wiki <slug>` to open one, "
    "`wiki write` to keep one. Steps that worked: `wiki skill` keeps them, `wiki find <words>` finds them. What to do in a kind of spot: `wiki way`, offered back when that spot returns (forms: `wiki help`). What you found out about how you work: `wiki finding` keeps it. A scratch page is not a memory and not a core page."
)


def test_the_brief_holds_the_paint_sentence_at_the_measured_length():
    assert PAINT_SENTENCE in DIG_BRIEF_LINE
    assert len(PAINT_SENTENCE) == 136
    assert "Your play ledger: `orion.dig play`." in DIG_BRIEF_LINE
    assert "Work in play, specs with their PRs and sessions: `orion.dig arcs`." in DIG_BRIEF_LINE
    assert WIKI_SENTENCE in DIG_BRIEF_LINE
    assert DIG_BRIEF_LINE.endswith("Guarded pages: `orion.dig pages`, then `page <slug>`.")
    assert "ref with-you" in DIG_BRIEF_LINE
    assert len(DIG_BRIEF_LINE) == 2153  # measured 2027-01-01: 2099 + with-you (54)
    assert MAX_BRIEF_CHARS == 2153


def test_no_turn_and_an_empty_prompt_do_not_call_the_hub():
    posts = []

    def post(*args):
        posts.append(args)

    no_turn = cmd_paint(["a blue stair"], post=post, environ={"ORION_DIG_HUB_URL": "http://hub.test"})
    empty = cmd_paint([], post=post, environ=ENV)
    blank = cmd_paint(["   "], post=post, environ=ENV)
    assert no_turn == "not queued: this only works inside a turn"
    assert empty == "not queued: paint needs the words of the picture"
    assert blank == empty
    assert posts == []


def _through_the_parser(monkeypatch, tmp_path, *argv):
    """Run the dig's real `main` with a recording Hub. Returns the prompts that reached it."""
    from orion.dig import __main__ as dig
    from orion.dig import paint

    seen = []

    def post(url, payload, timeout):
        seen.append(payload["prompt"])
        return {"status": "queued", "turn_correlation_id": "turn-7-full", "run_id": "run-1",
                "prompt": payload["prompt"]}

    monkeypatch.setattr(paint, "_post_json", post)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    assert dig.main(["--dig", "t", "paint", *argv]) == 0
    return seen


@pytest.mark.parametrize("argv, flag", [
    (["--help"], "--help"),
    (["-h"], "-h"),
    (["a blue stair", "--verbose"], "--verbose"),
    (["a cat", "--dig", "2026-12-25"], "--dig"),
    (["a cat", "--dig=2026-12-25"], "--dig=2026-12-25"),
    (["--dig", "2026-12-25", "a cat"], "--dig"),
    (["a", "--help", "on", "the", "wall"], "--help"),
    (["--", "--cat"], "--cat"),
])
def test_an_option_anywhere_is_never_an_asked_picture(monkeypatch, tmp_path, capsys, argv, flag):
    """Live 2026-12-24: `dig paint --help` asked for a picture prompted `--help`. It spent one of the
    six day slots and a diffusion run, and the picture was sent in chat and by email."""
    assert _through_the_parser(monkeypatch, tmp_path, *argv) == []
    out = capsys.readouterr().out
    assert f"not queued: {flag} reads as a command flag, not the words of a picture" in out
    assert "Quote the whole picture as one argument." in out
    # The refusal leaves a file, so refusals can be counted. No ledger row says one happened.
    kept = json.loads((tmp_path / "dig" / "t" / "paint-1.json").read_text(encoding="utf-8"))
    assert kept["text"].startswith(f"not queued: {flag} reads as a command flag")


@pytest.mark.parametrize("argv", [["help"], ["help", "me", "paint"]])
def test_paint_help_prints_the_usage(monkeypatch, tmp_path, capsys, argv):
    assert _through_the_parser(monkeypatch, tmp_path, *argv) == []
    assert "usage: python -P -m orion.dig paint" in capsys.readouterr().out


@pytest.mark.parametrize("argv, prompt", [
    (["--cat in the snow"], "--cat in the snow"),
    (["a --help on the wall"], "a --help on the wall"),
    (["--mood=blue stair at dusk"], "--mood=blue stair at dusk"),
    (["help arriving at a lighthouse"], "help arriving at a lighthouse"),
    (["-5", "degrees", "under", "a", "streetlight"], "-5 degrees under a streetlight"),
    (["a", "cat", "-", "asleep"], "a cat - asleep"),
    (["a", "cat", "---", "asleep"], "a cat --- asleep"),
    (["-ish", "light", "at", "dusk"], "-ish light at dusk"),
    (["-élan", "in", "the", "snow"], "-élan in the snow"),
])
def test_quoted_words_and_plain_dashes_still_paint(monkeypatch, tmp_path, argv, prompt):
    assert _through_the_parser(monkeypatch, tmp_path, *argv) == [prompt]


def test_words_past_the_painters_limit_are_refused_and_a_long_prompt_goes_whole():
    seen = []

    def post(url, payload, timeout):
        seen.append(payload["prompt"])
        return {"status": "queued", "turn_correlation_id": "t", "run_id": "r", "prompt": payload["prompt"]}

    whole = " ".join(f"word{i}" for i in range(100))
    assert f"prompt: {whole}" in cmd_paint([whole], post=post, environ=ENV)
    assert cmd_paint(["x" * 701], post=post, environ=ENV).startswith(
        "not queued: the words are 701 characters and the painter reads 700.")
    assert seen == [whole]


def test_a_queued_receipt_quotes_the_hub_prompt_and_the_full_turn_id():
    seen = []

    def post(url, payload, timeout):
        seen.append((url, payload, timeout))
        return {
            "status": "queued", "turn_correlation_id": "turn-7-full", "run_id": "run-1",
            "prompt": "a blue stair",
        }

    text = cmd_paint(["a", "blue", "stair"], post=post, environ=ENV)
    assert seen[0][0] == "http://hub.test:8080/api/paint"
    assert seen[0][1] == {"turn_id": "turn-7-full", "prompt": "a blue stair"}
    assert text == "\n".join([
        "queued",
        "correlation id: turn-7-full",
        "run: run-1",
        "prompt: a blue stair",
        "The picture is not ready. It will come back in this chat and by email.",
    ])


def test_paint_last_night_is_a_prompt():
    def post(url, payload, timeout):
        return {
            "status": "queued", "turn_correlation_id": "turn-7-full", "run_id": "run-1",
            "prompt": payload["prompt"],
        }

    text = cmd_paint(["last", "night"], post=post, environ=ENV)
    assert text.startswith("queued\n")
    assert "prompt: last night" in text


def test_already_queued_and_the_day_cap_and_an_unreachable_hub():
    already = cmd_paint(["a blue stair"], post=lambda *a: {
        "status": "already_queued", "turn_correlation_id": "turn-7-full", "run_id": "run-1",
    }, environ=ENV)
    assert already == "\n".join([
        "already queued this turn",
        "correlation id: turn-7-full",
        "run: run-1",
    ])
    cap = cmd_paint(["a blue stair"], post=lambda *a: {
        "status": "refused", "reason": "day_cap", "count": 6,
    }, environ=ENV)
    assert cap == "not queued: 6 pictures already asked for today\ncount: 6"

    def down(*args):
        raise urllib.error.URLError("down")

    text = cmd_paint(["a blue stair"], post=down, environ=ENV)
    assert text.startswith("not queued:")
    assert not text.startswith("queued")


def test_paint_last_copies_the_file_into_the_dig_home_and_does_not_post(tmp_path):
    posts = []

    def get(url, timeout):
        if url == "http://hub.test:8080/api/paint/last":
            return {
                "status": "ready", "run_id": "run-9", "turn_correlation_id": "turn-9",
                "prompt": "a blue stair", "caption": "blue glass", "file_sha256": SHA,
            }
        if url == "http://hub.test:8080/api/paint/file/run-9":
            return PNG
        raise AssertionError(url)

    text = cmd_paint(["last"], post=lambda *a: posts.append(a), get=get, environ=ENV, home=tmp_path)
    day = datetime.now(ZoneInfo("America/Denver")).date().isoformat()
    dest = tmp_path / "paint" / day / f"{SHA}.png"
    assert dest.read_bytes() == PNG
    assert f"saved: {dest} (1 KB, sha256 {SHA[:12]})" in text
    assert "To see it, open that path with your Read tool." in text
    assert "seen: blue glass" in text
    assert posts == []


def test_paint_last_waiting_failed_and_none_write_no_file(tmp_path):
    def ask(body):
        return cmd_paint(["last"], get=lambda *a: body, environ=ENV, home=tmp_path)

    waiting = ask({
        "status": "waiting", "turn_correlation_id": "turn-9", "run_id": "run-9", "prompt": "a blue stair",
    })
    failed = ask({
        "status": "failed", "turn_correlation_id": "turn-9", "run_id": "run-9",
        "prompt": "a blue stair", "failure_reason": "no picture",
    })
    assert "still waiting" in waiting and "The picture is not ready." in waiting
    assert "failed: no picture" in failed
    assert ask({"status": "none"}) == "no picture yet"
    assert list(tmp_path.rglob("*")) == []


def test_paint_last_says_when_the_file_is_missing(tmp_path):
    def get(url, timeout):
        if url.endswith("/last"):
            return {
                "status": "ready", "run_id": "run-9", "turn_correlation_id": "turn-9",
                "prompt": "a blue stair", "caption": "blue glass", "file_sha256": SHA,
            }
        raise urllib.error.HTTPError(url, 404, "missing", {}, io.BytesIO(b""))

    text = cmd_paint(["last"], get=get, environ=ENV, home=tmp_path)
    assert "file: the file was missing" in text
    assert list(tmp_path.rglob("*.png")) == []


def test_paint_last_raises_when_the_hub_cannot_be_heard(tmp_path):
    def get(url, timeout):
        raise urllib.error.URLError("down")

    with pytest.raises(PaintError, match="could not reach the Hub"):
        cmd_paint(["last"], get=get, environ=ENV, home=tmp_path)


def test_the_dig_command_prints_paint_answers_whole(tmp_path, monkeypatch):
    """Live 2026-12-23: `dig paint last` crashed with a TypeError. The answer is one string, and the
    dig's line cap was handed the string instead of its lines."""
    from orion.dig import __main__ as dig_main

    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setenv("ORION_DIG_HUB_URL", "http://hub.test:8080")
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7-full")
    waiting = {"status": "waiting", "run_id": "run-9", "turn_correlation_id": "turn-9", "prompt": "a blue stair"}
    last = dig_main.cmd_paint(["last"], dig_main.Out("2026-12-23"), get=lambda *_: waiting)
    assert last.split("\n")[:5] == [
        "correlation id: turn-9", "run: run-9", "prompt: a blue stair", "still waiting", "The picture is not ready.",
    ]
    queued = {"status": "queued", "run_id": "run-10", "turn_correlation_id": "turn-7-full", "prompt": "a blue stair"}
    asked = dig_main.cmd_paint(["a blue stair"], dig_main.Out("2026-12-23"), post=lambda *_: queued)
    assert asked.startswith("queued\ncorrelation id: turn-7-full\n")
