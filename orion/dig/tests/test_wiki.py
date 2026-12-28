"""Swing 1 of Orion's scratch wiki: store, versions, open log, prompt wall.

Spec: docs/superpowers/specs/2026-12-25-orion-wiki-scratch-design.md
Made-up page text only. Temp folder, no live disk.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from orion.dig import __main__ as dig
from orion.harness.prefix import compile_harness_prefix
from orion.harness.tests.fixtures import make_grounding_capsule, make_thought
from orion.schemas.harness_finalize import HarnessRepairOverlayV1

TURN = "turn-wiki-1"
BODY = "The office cat sat on the sill."
TITLE = "Cats"
SLUG = "cats"
SECRET = "zzsecretname"


def _deny_hash(word: str = SECRET) -> str:
    return hashlib.sha256(word.encode("utf-8")).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    deny = repo / "config" / "privacy" / "personal_terms.sha256"
    deny.parent.mkdir(parents=True)
    deny.write_text(_deny_hash() + "\n")
    monkeypatch.setenv("ORION_DIG_HOME", str(home))
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(repo))
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", TURN)
    monkeypatch.setenv("ORION_DIG_WIKI_ENABLED", "true")
    return tmp_path


def run(capsys, *argv):
    code = dig.main(["--dig", "t", *argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def wiki_dir(world: Path) -> Path:
    return world / "home" / "wiki"


def opens_path(world: Path) -> Path:
    return wiki_dir(world) / ".opens.jsonl"


def test_write_creates_version_files_and_a_second_write_keeps_v1(world, capsys):
    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, BODY)
    assert code == 0, err
    current = wiki_dir(world) / f"{SLUG}.md"
    v1 = wiki_dir(world) / f"{SLUG}.v1.md"
    assert current.exists() and v1.exists()
    assert current.read_text(encoding="utf-8") == v1.read_text(encoding="utf-8")
    text = v1.read_text(encoding="utf-8")
    assert text.startswith(f"wiki:{SLUG} v1 turn:{TURN} written:")
    assert f"\n{TITLE}\n{BODY}" in text
    first = v1.read_text(encoding="utf-8")

    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, "The office cat moved to the rug.")
    assert code == 0, err
    v2 = wiki_dir(world) / f"{SLUG}.v2.md"
    assert v2.exists()
    assert v1.read_text(encoding="utf-8") == first
    assert "v2" in current.read_text(encoding="utf-8")
    assert current.read_text(encoding="utf-8") == v2.read_text(encoding="utf-8")


@pytest.mark.parametrize("slug", ["../x", "Cats", ""])
def test_a_bad_slug_is_refused_and_writes_nothing(world, capsys, slug):
    argv = ["wiki", "write", slug, TITLE, BODY] if slug != "" else ["wiki", "write", TITLE, BODY]
    if slug == "":
        argv = ["wiki", "write", "", TITLE, BODY]
    code, out, err = run(capsys, *argv)
    assert code != 0
    assert not wiki_dir(world).exists() or not any(wiki_dir(world).glob("*.md"))


def test_a_write_over_8000_bytes_is_refused_and_names_the_cap(world, capsys):
    # Body alone is under 8,000; the stored file (metadata + title + body) is over.
    body = "x" * 7950
    stored_guess = len(
        f"wiki:{SLUG} v1 turn:{TURN} written:2026-12-25T00:00:00Z\n{TITLE}\n{body}\n".encode()
    )
    assert stored_guess > 8000
    assert len(body.encode()) < 8000
    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, body)
    assert code != 0
    assert "8000" in (out + err)
    assert not (wiki_dir(world) / f"{SLUG}.md").exists()


def test_page_201_and_version_51_are_refused(world, capsys):
    for i in range(200):
        code, _, err = run(capsys, "wiki", "write", f"p{i:03d}", "T", f"Body number {i} stays short.")
        assert code == 0, err
    code, out, err = run(capsys, "wiki", "write", "p200", "T", "This would be page 201.")
    assert code != 0
    assert "200" in (out + err)
    assert not (wiki_dir(world) / "p200.md").exists()

    for n in range(2, 51):
        code, _, err = run(capsys, "wiki", "write", "p000", "T", f"Rewrite {n} of the first page.")
        assert code == 0, err
    code, out, err = run(capsys, "wiki", "write", "p000", "T", "This would be version 51.")
    assert code != 0
    assert "50" in (out + err)
    assert not (wiki_dir(world) / "p000.v51.md").exists()


def test_list_prints_slug_title_and_open_count_and_does_not_log_an_open(world, capsys):
    assert run(capsys, "wiki", "write", SLUG, TITLE, BODY)[0] == 0
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert SLUG in out and TITLE in out
    assert "opens:0" in out
    assert not opens_path(world).exists()


def test_list_over_the_print_cap_writes_the_full_list_under_dig(world, capsys):
    for i in range(45):
        assert run(capsys, "wiki", "write", f"n{i:02d}", f"Title {i}", f"Short body {i}.")[0] == 0
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "showing" in out or "cut" in out or len(out.splitlines()) <= dig.MAX_LINES
    files = sorted((world / "home" / "dig" / "t").glob("wiki-[0-9]*.json"))
    assert files, out
    payload = json.loads(files[-1].read_text(encoding="utf-8"))
    assert len(payload["pages"]) == 45


def test_open_prints_the_body_and_appends_one_open_line(world, capsys):
    assert run(capsys, "wiki", "write", SLUG, TITLE, BODY)[0] == 0
    code, out, err = run(capsys, "wiki", SLUG)
    assert code == 0, err
    assert BODY in out
    lines = opens_path(world).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["slug"] == SLUG and row["version"] == 1 and row["turn_id"] == TURN
    assert row["opened_at"].endswith("Z")

    code, out, err = run(capsys, "wiki", "missing-page")
    assert code != 0
    assert len(opens_path(world).read_text(encoding="utf-8").splitlines()) == 1

    code, out, err = run(capsys, "wiki", "history", SLUG)
    assert code == 0, err
    assert len(opens_path(world).read_text(encoding="utf-8").splitlines()) == 1


def test_every_wiki_form_without_a_turn_id_is_refused(world, capsys, monkeypatch):
    monkeypatch.delenv("ORION_TURN_CORRELATION_ID", raising=False)
    for argv in (
        ["wiki"],
        ["wiki", "--include-archived"],
        ["wiki", SLUG],
        ["wiki", "write", SLUG, TITLE, BODY],
        ["wiki", "history", SLUG],
        ["wiki", "history", SLUG, "1"],
    ):
        code, out, err = run(capsys, *argv)
        assert code != 0, argv
        assert "ORION_TURN_CORRELATION_ID" in (out + err)
    assert not wiki_dir(world).exists() or not any(wiki_dir(world).glob("*.md"))


def test_the_kill_switch_refuses_every_form(world, capsys, monkeypatch):
    monkeypatch.setenv("ORION_DIG_WIKI_ENABLED", "0")
    for argv in (
        ["wiki"],
        ["wiki", "--include-archived"],
        ["wiki", SLUG],
        ["wiki", "write", SLUG, TITLE, BODY],
        ["wiki", "history", SLUG],
        ["wiki", "history", SLUG, "1"],
    ):
        code, out, err = run(capsys, *argv)
        assert code != 0, argv
        assert "ORION_DIG_WIKI_ENABLED" in (out + err)


def test_personal_terms_in_slug_title_or_body_refuse_and_name_the_line(world, capsys):
    code, out, err = run(capsys, "wiki", "write", f"about-{SECRET}", TITLE, BODY)
    assert code != 0
    assert "line" in (out + err).lower()
    assert SECRET not in (out + err)

    code, out, err = run(capsys, "wiki", "write", SLUG, f"About {SECRET}", BODY)
    assert code != 0
    assert "2" in (out + err) or "line" in (out + err).lower()

    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, f"A note about {SECRET} here.")
    assert code != 0
    assert "3" in (out + err) or "line" in (out + err).lower()
    assert not (wiki_dir(world) / f"{SLUG}.md").exists()


def test_an_unreadable_denylist_refuses_the_write(world, capsys, monkeypatch):
    deny = world / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.unlink()
    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, BODY)
    assert code != 0
    assert not (wiki_dir(world) / f"{SLUG}.md").exists()


def test_a_personal_term_in_a_link_target_refuses_the_write(world, capsys):
    code, out, err = run(capsys, "wiki", "write", SLUG, TITLE, f"See [[{SECRET}]] later.")
    assert code != 0
    assert SECRET not in (out + err)
    assert not (wiki_dir(world) / f"{SLUG}.md").exists()


def test_a_missing_link_is_kept_and_named_on_open(world, capsys):
    body = "See [[missing-page]] for the rest."
    assert run(capsys, "wiki", "write", SLUG, TITLE, body)[0] == 0
    stored = (wiki_dir(world) / f"{SLUG}.md").read_text(encoding="utf-8")
    assert "[[missing-page]]" in stored
    code, out, err = run(capsys, "wiki", SLUG)
    assert code == 0, err
    assert "missing-page" in out
    assert not (wiki_dir(world) / "missing-page.md").exists()


def test_help_lists_the_five_wiki_forms(world, capsys):
    code, out, err = run(capsys, "help")
    assert code == 0, err
    for form in ("wiki", "wiki <slug>", "wiki write", "wiki history"):
        assert form in out


def test_empty_title_or_body_is_refused(world, capsys):
    assert run(capsys, "wiki", "write", SLUG, "   ", BODY)[0] != 0
    assert run(capsys, "wiki", "write", SLUG, TITLE, "  ")[0] != 0


def test_history_lists_versions_and_can_print_one(world, capsys):
    assert run(capsys, "wiki", "write", SLUG, TITLE, BODY)[0] == 0
    assert run(capsys, "wiki", "write", SLUG, TITLE, "The office cat moved to the rug.")[0] == 0
    code, out, err = run(capsys, "wiki", "history", SLUG)
    assert code == 0, err
    assert "v1" in out and "v2" in out
    assert BODY not in out
    code, out, err = run(capsys, "wiki", "history", SLUG, "1")
    assert code == 0, err
    assert BODY in out


def test_a_slug_that_later_hits_the_denylist_is_stale(world, capsys):
    assert run(capsys, "wiki", "write", "walkway", TITLE, BODY)[0] == 0
    deny = world / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.write_text(_deny_hash() + "\n" + hashlib.sha256(b"walkway").hexdigest() + "\n")
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "STALE" in out
    code, out, err = run(capsys, "wiki", "walkway")
    assert code != 0
    assert BODY not in out
    assert "STALE" in (out + err)
    code, out, err = run(capsys, "wiki", "history", "walkway", "1")
    assert code != 0
    assert BODY not in (out + err)
    assert "STALE" in (out + err)


def test_a_stale_page_does_not_use_up_a_store_slot(world, capsys):
    assert run(capsys, "wiki", "write", "walkway", "T", "Body number 0 stays short.")[0] == 0
    for i in range(1, 200):
        assert run(capsys, "wiki", "write", f"p{i:03d}", "T", f"Body number {i} stays short.")[0] == 0
    # At 200 live pages, page 201 is refused.
    assert run(capsys, "wiki", "write", "p200", "T", "Refused while all 200 are live.")[0] != 0
    deny = world / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.write_text(_deny_hash() + "\n" + hashlib.sha256(b"walkway").hexdigest() + "\n")
    code, out, err = run(capsys, "wiki", "write", "p200", "T", "A new page after one slug went stale.")
    assert code == 0, err
    assert (wiki_dir(world) / "p200.md").exists()
    assert (wiki_dir(world) / "walkway.md").exists()
    assert not [p for p in wiki_dir(world).iterdir() if ".tmp." in p.name]


def test_carriage_return_in_title_is_refused(world, capsys):
    code, _out, err = run(capsys, "wiki", "write", "cr-title", "One\rTwo", BODY)
    assert code != 0
    assert "newline" in err


def test_built_prompt_does_not_carry_a_fixture_wiki_body(world, monkeypatch):
    wiki = wiki_dir(world)
    wiki.mkdir()
    marker = "UNIQUE_WIKI_BODY_MUST_NOT_ENTER_THE_PROMPT"
    (wiki / "cats.md").write_text(
        f"wiki:cats v1 turn:{TURN} written:2026-12-25T00:00:00Z\nCats\n{marker}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ORION_DIG_HOME", str(world / "home"))
    thought = make_thought(grounding_capsule=make_grounding_capsule())
    prompt = compile_harness_prefix(
        thought,
        repair_overlay=HarnessRepairOverlayV1(),
        user_message="what did I write?",
    )
    assert marker not in prompt
    assert "wiki:cats" not in prompt


@pytest.mark.parametrize("slug", ["write", "history", "help"])
def test_a_command_word_is_refused_as_a_slug(world, capsys, slug):
    code, out, err = run(capsys, "wiki", "write", slug, TITLE, BODY)
    assert code != 0
    assert "wiki command" in (out + err)
    assert not (wiki_dir(world) / f"{slug}.md").exists()


@pytest.mark.parametrize("flag", ["help", "--help", "-h"])
def test_wiki_help_prints_usage_without_touching_wiki_disk(world, capsys, monkeypatch, flag):
    monkeypatch.delenv("ORION_TURN_CORRELATION_ID", raising=False)
    code, out, err = run(capsys, "wiki", flag)
    assert code == 0, err
    assert "wiki [--include-archived]" in out
    assert "wiki write <slug>" in out
    assert "full:" not in out
    assert not wiki_dir(world).exists()
    assert not (world / "home" / "dig").exists()


def test_a_title_that_later_hits_the_denylist_is_withheld_until_rewritten(world, capsys):
    assert run(capsys, "wiki", "write", SLUG, "Walkway notes", BODY)[0] == 0
    deny = world / "repo" / "config" / "privacy" / "personal_terms.sha256"
    deny.write_text(_deny_hash() + "\n" + hashlib.sha256(b"walkway").hexdigest() + "\n")
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "Walkway" not in out and "title withheld" in out and SLUG in out
    assert run(capsys, "wiki", "write", SLUG, TITLE, BODY)[0] == 0
    code, out, err = run(capsys, "wiki")
    assert TITLE in out and "title withheld" not in out


def test_archive_hides_unused_pages_keeps_recently_opened_and_restores_on_open(world, capsys):
    from datetime import datetime, timezone
    from orion.dig import wiki as wiki_mod

    wdir = wiki_dir(world)
    wdir.mkdir(parents=True)
    # Two pages written 40 days ago: one stays unused, one has an Orion-turn open 5 days ago,
    # and a third has only a null-turn_id open (which must NOT save it).
    old_written = "2026-11-10T00:00:00Z"
    for slug, title in (("stale-draft", "Old Draft"), ("kept-by-turn", "Kept Draft"), ("null-open", "Null Open")):
        stored = f"wiki:{slug} v1 turn:{TURN} written:{old_written}\n{title}\nBody for {slug}.\n"
        (wdir / f"{slug}.md").write_text(stored, encoding="utf-8")
        (wdir / f"{slug}.v1.md").write_text(stored, encoding="utf-8")
    (wdir / ".opens.jsonl").write_text(
        json.dumps({"slug": "kept-by-turn", "version": 1, "turn_id": "unprompted-turn-9", "opened_at": "2026-12-22T00:00:00Z"}) + "\n"
        + json.dumps({"slug": "null-open", "version": 1, "turn_id": None, "opened_at": "2026-12-25T00:00:00Z"}) + "\n",
        encoding="utf-8",
    )

    now = datetime(2026, 12, 27, 0, 0, 0, tzinfo=timezone.utc)
    res = wiki_mod.archive_unused(now=now, days=30)
    assert res["checked"] == 3
    assert set(res["archived_slugs"]) == {"stale-draft", "null-open"}
    assert res["archived"] == 2
    # Running again is idempotent: no duplicate status lines.
    res2 = wiki_mod.archive_unused(now=now, days=30)
    assert res2["archived"] == 0 and res2["skipped_archived"] == 2

    # Default `wiki` hides archived pages and says how many are hidden.
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "kept-by-turn" in out
    assert "stale-draft" not in out and "null-open" not in out
    assert "2 archived" in out and "--include-archived" in out

    # `--include-archived` shows them marked ARCHIVED.
    code, out, err = run(capsys, "wiki", "--include-archived")
    assert code == 0, err
    assert "stale-draft" in out and "ARCHIVED" in out

    # `wiki history` does NOT restore an archived page and does NOT log an open.
    opens_before = len((wdir / ".opens.jsonl").read_text(encoding="utf-8").splitlines())
    code, out, err = run(capsys, "wiki", "history", "stale-draft")
    assert code == 0, err
    assert len((wdir / ".opens.jsonl").read_text(encoding="utf-8").splitlines()) == opens_before
    assert wiki_mod._statuses(wdir)["stale-draft"]["status"] == "archived"

    # Opening `stale-draft` prints it, logs an open, and restores it to draft.
    code, out, err = run(capsys, "wiki", "stale-draft")
    assert code == 0, err
    assert "Body for stale-draft." in out
    assert "restored" in out
    assert wiki_mod._statuses(wdir)["stale-draft"]["status"] == "draft"
    code, out, err = run(capsys, "wiki")
    assert "stale-draft" in out and "1 archived" in out


def test_archive_unused_does_not_create_wiki_dir_when_absent(world):
    from orion.dig import wiki as wiki_mod

    res = wiki_mod.archive_unused()
    assert res == {"checked": 0, "archived": 0, "skipped_archived": 0, "archived_slugs": []}
    assert not wiki_dir(world).exists()


def test_archived_pages_still_count_toward_200_page_cap_and_write_restores(world, capsys):
    from datetime import datetime, timezone
    from orion.dig import wiki as wiki_mod

    wdir = wiki_dir(world)
    wdir.mkdir(parents=True)
    old_written = "2026-10-01T00:00:00Z"
    for i in range(200):
        slug = f"p{i:03d}"
        stored = f"wiki:{slug} v1 turn:{TURN} written:{old_written}\nT\nBody {i}.\n"
        (wdir / f"{slug}.md").write_text(stored, encoding="utf-8")
        (wdir / f"{slug}.v1.md").write_text(stored, encoding="utf-8")
    res = wiki_mod.archive_unused(now=datetime(2026, 12, 27, tzinfo=timezone.utc), days=30)
    assert res["archived"] == 200
    # Archived pages can be restored on open and stay in the guard, so page 201 is still refused.
    code, out, err = run(capsys, "wiki", "write", "p200", "T", "Would be page 201.")
    assert code != 0 and "200" in (out + err)
    # Rewriting an archived page restores it to draft.
    code, out, err = run(capsys, "wiki", "write", "p000", "T", "Rewritten body.")
    assert code == 0, err
    assert wiki_mod._statuses(wdir)["p000"]["status"] == "draft"


def test_shelf_readers_never_write_opens_or_status_and_list_omits_bodies(world, capsys):
    from orion.dig import wiki as wiki_mod

    assert run(capsys, "wiki", "write", SLUG, TITLE, f"{BODY} See [[other-page]].")[0] == 0
    assert run(capsys, "wiki", "write", SLUG, TITLE, "Second version body text.")[0] == 0
    assert not opens_path(world).exists()
    assert not (wiki_dir(world) / ".status.jsonl").exists()

    listing = wiki_mod.shelf_list()
    assert listing["wiki_dir_present"] is True
    assert len(listing["pages"]) == 1
    item = listing["pages"][0]
    assert item["slug"] == SLUG and item["version"] == 2 and item["archived"] is False
    assert "body" not in item

    page = wiki_mod.shelf_page(SLUG)
    assert page["body"] == "Second version body text."
    assert len(page["versions"]) == 2
    assert not opens_path(world).exists()
    assert not (wiki_dir(world) / ".status.jsonl").exists()

    v1 = wiki_mod.shelf_version(SLUG, 1)
    assert BODY in v1["body"] and v1["version"] == 1
    assert not opens_path(world).exists()
    assert not (wiki_dir(world) / ".status.jsonl").exists()


def test_nested_folders_write_list_open_history_links_find_archive_and_guards(world, capsys, tmp_path):
    from datetime import datetime, timezone
    from orion.dig import wiki as wiki_mod

    nested = "emergence-case-studies/grader-runs"
    deep = "notes/2026/dec/room-sketch"

    # Write v1 and v2 into nested folders (including 4-segment depth).
    code, out, err = run(capsys, "wiki", "write", nested, "Grader Runs", "Notes linking [[notes/2026/dec/room-sketch]] and [[missing/ref]].")
    assert code == 0, err
    assert (wiki_dir(world) / "emergence-case-studies" / "grader-runs.md").is_file()
    assert (wiki_dir(world) / "emergence-case-studies" / "grader-runs.v1.md").is_file()

    code, out, err = run(capsys, "wiki", "write", nested, "Grader Runs v2", "Updated notes linking [[notes/2026/dec/room-sketch]] and [[missing/ref]].")
    assert code == 0, err
    assert (wiki_dir(world) / "emergence-case-studies" / "grader-runs.v2.md").is_file()

    code, out, err = run(capsys, "wiki", "write", deep, "Room Sketch", "Deeply nested note.")
    assert code == 0, err

    # Full list shows both nested paths; dig result JSON stem has no '/' so out.write() succeeds.
    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert nested in out and deep in out

    # Folder listing works with or without trailing slash, and never writes .opens.jsonl.
    assert not opens_path(world).exists()
    code, out, err = run(capsys, "wiki", "emergence-case-studies/")
    assert code == 0, err
    assert nested in out and deep not in out
    code, out, err = run(capsys, "wiki", "emergence-case-studies")
    assert code == 0, err
    assert nested in out and deep not in out
    assert not opens_path(world).exists()

    # Opening nested page prints body, resolves existing nested link, flags missing nested link, logs open.
    code, out, err = run(capsys, "wiki", nested)
    assert code == 0, err
    assert "Updated notes linking" in out
    assert "missing: missing/ref" in out
    assert "notes/2026/dec/room-sketch" not in out.split("missing:", 1)[-1]
    assert opens_path(world).is_file()
    assert json.loads(opens_path(world).read_text(encoding="utf-8").splitlines()[-1])["slug"] == nested

    # History works on nested page and version 1.
    code, out, err = run(capsys, "wiki", "history", nested)
    assert code == 0 and "v1" in out and "v2" in out
    code, out, err = run(capsys, "wiki", "history", nested, "1")
    assert code == 0 and "Notes linking" in out

    # Find matches words in folder names too.
    code, out, err = run(capsys, "wiki", "find", "emergence")
    assert code == 0 and nested in out

    # Archive and restore work on nested slugs.
    future = datetime(2027, 6, 1, tzinfo=timezone.utc)
    res = wiki_mod.archive_unused(now=future, days=30)
    assert nested in res["archived_slugs"] and deep in res["archived_slugs"]
    code, out, err = run(capsys, "wiki", "emergence-case-studies/")
    assert code == 0 and "no active wiki pages in emergence-case-studies/" in out
    code, out, err = run(capsys, "wiki", "--include-archived", "emergence-case-studies/")
    assert code == 0 and nested in out and "ARCHIVED" in out
    code, out, err = run(capsys, "wiki", nested)
    assert code == 0 and "restored from archived to draft" in out

    # Personal-terms hit inside a folder segment is refused.
    code, out, err = run(capsys, "wiki", "write", f"{SECRET}-folder/page", "T", "Body.")
    assert code != 0 and "personal-terms hit in slug" in (out + err)

    # Reserved folders/names, bad segments, traversal, and depth > 4 are refused.
    for bad in ("pending", "pending/x", "versions", "notes/versions", "a/versions/x", "write/x", "move/x", "a/b/c/d/e", "/a/b", "a/b/", "a//b", "a/../b", "a/Bad"):
        code, _, _ = run(capsys, "wiki", "write", bad, "T", "Body.")
        assert code != 0, bad

    # Hand-moved page into a folder is discovered under its disk path even if metadata header has old slug.
    moved_dir = wiki_dir(world) / "moved-notes"
    moved_dir.mkdir(parents=True, exist_ok=True)
    (moved_dir / "hand-placed.md").write_text(
        f"wiki:old-flat-slug v1 turn:{TURN} written:2026-12-28T01:00:00Z\nHand Placed\nBody moved by hand.\n",
        encoding="utf-8",
    )
    listing = wiki_mod.shelf_list()
    slugs = [p["slug"] for p in listing["pages"]]
    assert "moved-notes/hand-placed" in slugs
    assert "moved-notes" in listing["folders"]
    assert wiki_mod.shelf_page("moved-notes/hand-placed")["body"] == "Body moved by hand."

    # Symlinked folder inside wiki/ is ignored on list and refused on open/write.
    outside_dir = tmp_path / "outside-folder"
    outside_dir.mkdir()
    (outside_dir / "leak.md").write_text(
        f"wiki:sym/leak v1 turn:{TURN} written:2026-12-28T01:00:00Z\nLeak\nOutside.\n",
        encoding="utf-8",
    )
    (wiki_dir(world) / "sym").symlink_to(outside_dir)
    assert "sym/leak" not in [p["slug"] for p in wiki_mod.shelf_list()["pages"]]
    assert run(capsys, "wiki", "sym/leak")[0] != 0
    assert run(capsys, "wiki", "write", "sym/new-page", "T", "Body.")[0] != 0

    # Folder forms still respect kill-switch and turn-id guard before touching disk or folder validation.
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv("ORION_TURN_CORRELATION_ID", raising=False)
        for argv in (["wiki", "emergence-case-studies/"], ["wiki", "emergence-case-studies"], ["wiki", "--include-archived", "emergence-case-studies/"]):
            code, _, err = run(capsys, *argv)
            assert code != 0 and "ORION_TURN_CORRELATION_ID" in err, argv
        mp.setenv("ORION_TURN_CORRELATION_ID", TURN)
        mp.setenv("ORION_DIG_WIKI_ENABLED", "0")
        for argv in (["wiki", "emergence-case-studies/"], ["wiki", "emergence-case-studies"], ["wiki", "--include-archived", "emergence-case-studies/"]):
            code, _, err = run(capsys, *argv)
            assert code != 0 and "ORION_DIG_WIKI_ENABLED" in err, argv


def test_wiki_move_and_hand_move_preserve_opens_status_and_archive_survival(world, capsys):
    from datetime import datetime, timedelta, timezone
    from orion.dig import wiki as wiki_mod

    now = datetime.now(timezone.utc)
    old_written = (now - timedelta(days=50)).strftime("%Y-%m-%dT%H:%M:%SZ")
    recent_open = (now - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    wdir = wiki_dir(world)
    wdir.mkdir(parents=True)

    # Seed aged pages (written 50d ago so written_at alone WOULD archive them!) plus a no-open control page.
    def seed_aged(slug: str, body: str, *, opens: int = 0):
        stored = f"wiki:{slug} v1 turn:{TURN} written:{old_written}\nTitle {slug}\n{body}\n"
        (wdir / f"{slug}.md").write_text(stored, encoding="utf-8")
        (wdir / f"{slug}.v1.md").write_text(stored, encoding="utf-8")
        if opens:
            with (wdir / ".opens.jsonl").open("a", encoding="utf-8") as fh:
                for _ in range(opens):
                    fh.write(json.dumps({"slug": slug, "version": 1, "turn_id": TURN, "opened_at": recent_open}) + "\n")

    seed_aged("flat-thing", "First draft.", opens=2)
    seed_aged("linker", "Points at [[flat-thing]].", opens=2)
    seed_aged("hand-flat", "Hand moved body.", opens=2)
    seed_aged("vacated-src", "Vacated before reuse.", opens=5)
    seed_aged("control-unused", "No opens, written 50d ago.", opens=0)
    v1_bytes = (wdir / "flat-thing.v1.md").read_bytes()

    # 1. `wiki move` keeps version bytes, warns about inbound [[flat-thing]] links, and open_page shows moved link hint.
    moved = "emergence-case-studies/flat-thing"
    code, out, err = run(capsys, "wiki", "move", "flat-thing", moved)
    assert code == 0, err
    assert "moved wiki:flat-thing -> wiki:emergence-case-studies/flat-thing" in out
    assert "inbound [[flat-thing]] links still in 1 page(s): linker" in out
    assert not (wdir / "flat-thing.md").exists()
    assert (wdir / "emergence-case-studies" / "flat-thing.v1.md").read_bytes() == v1_bytes
    assert wiki_mod.shelf_page(moved)["opens"] == 2
    code, open_out, err = run(capsys, "wiki", "linker")
    assert code == 0 and f"moved links: flat-thing -> {moved}" in open_out

    # 2. Hand-move -> `wiki write` stamps durable inferred move and preserves opens.
    dest = wdir / "hand-moved"
    dest.mkdir()
    (wdir / "hand-flat.md").rename(dest / "hand-flat.md")
    (wdir / "hand-flat.v1.md").rename(dest / "hand-flat.v1.md")
    assert wiki_mod.shelf_page("hand-moved/hand-flat")["opens"] == 2
    assert run(capsys, "wiki", "write", "hand-moved/hand-flat", "Hand Flat v2", "Rewritten after hand move.")[0] == 0
    assert wiki_mod.shelf_page("hand-moved/hand-flat")["opens"] == 2

    # 3. Hand-move -> writing a BRAND-NEW page at the vacated slug does NOT steal the moved page's opens!
    hm_dir = wdir / "hm"
    hm_dir.mkdir()
    (wdir / "vacated-src.md").rename(hm_dir / "vacated-src.md")
    (wdir / "vacated-src.v1.md").rename(hm_dir / "vacated-src.v1.md")
    assert run(capsys, "wiki", "write", "vacated-src", "Brand New", "Stranger page at vacated slug.")[0] == 0
    assert wiki_mod.shelf_page("hm/vacated-src")["opens"] == 5
    assert wiki_mod.shelf_page("vacated-src")["opens"] == 0

    # 4. Discriminating survival check: written 50d ago, opened 10d ago -> ONLY open alias saves moved pages;
    #    control-unused (also 50d ago, 0 opens) IS archived in the exact same pass!
    res = wiki_mod.archive_unused(now=now, days=30)
    assert "control-unused" in res["archived_slugs"]
    assert moved not in res["archived_slugs"]
    assert "hm/vacated-src" not in res["archived_slugs"]


def test_header_collision_corrupt_moves_dot_dir_and_depth_refusal_are_reported_honestly(world, capsys):
    from orion.dig import wiki as wiki_mod

    # 1. Header-slug collision (hand-copy): neither copy inherits history, and collision is reported.
    assert run(capsys, "wiki", "write", "orig", "Orig", "Original body.")[0] == 0
    assert run(capsys, "wiki", "orig")[0] == 0
    orig_text = (wiki_dir(world) / "orig.md").read_text(encoding="utf-8")
    (wiki_dir(world) / "orig.md").unlink()
    (wiki_dir(world) / "orig.v1.md").unlink()
    for rel in ("a/one.md", "b/two.md"):
        p = wiki_dir(world) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(orig_text, encoding="utf-8")
    assert wiki_mod.shelf_page("a/one")["opens"] == 0
    assert wiki_mod.shelf_page("b/two")["opens"] == 0
    listing = wiki_mod.shelf_list()
    assert listing["alias_collisions"] == {"orig": ["a/one", "b/two"]}

    # 2. Good row beside corrupt .moves.jsonl lines: good row still resolves opens, corrupt lines counted & warned.
    assert run(capsys, "wiki", "write", "good-src", "Good", "Body.")[0] == 0
    assert run(capsys, "wiki", "good-src")[0] == 0
    assert run(capsys, "wiki", "move", "good-src", "notes/good-dst")[0] == 0
    with (wiki_dir(world) / ".moves.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"from":"orig","to":"a/one","moved_at":"not-a-date"}\n{truncated\n')
    assert wiki_mod.shelf_page("notes/good-dst")["opens"] == 1
    assert wiki_mod.shelf_page("a/one")["opens"] == 0
    assert wiki_mod.shelf_list()["moves_corrupt_lines"] == 2

    # 3. Dot-named markdown (.priv.md) and crashed atomic temp (.ctl.md.tmp.9999) are guarded AND reported unlisted.
    (wiki_dir(world) / ".priv.md").write_text("wiki:p v1 turn:t written:2026-12-28T01:00:00Z\nP\nDot md.\n", encoding="utf-8")
    (wiki_dir(world) / ".ctl.md.tmp.9999").write_text("wiki:c v1 turn:t written:2026-12-28T01:00:00Z\nC\nCrashed tmp.\n", encoding="utf-8")

    # 4. Dot-directory and >GUARD_MAX_DEPTH directory are counted as guard_skipped, NOT falsely claimed guarded.
    dot_dir = wiki_dir(world) / ".side"
    dot_dir.mkdir()
    (dot_dir / "quiet.md").write_text("wiki:q v1 turn:t written:2026-12-28T01:00:00Z\nQ\nQuiet.\n", encoding="utf-8")
    too_deep = wiki_dir(world).joinpath(*[f"d{i}" for i in range(wiki_mod.GUARD_MAX_DEPTH + 1)])
    too_deep.mkdir(parents=True)
    (too_deep / "deep.md").write_text("wiki:deep v1 turn:t written:2026-12-28T01:00:00Z\nD\nDeep.\n", encoding="utf-8")

    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "header-slug collision" in out
    assert "2 malformed line(s) in .moves.jsonl" in out
    assert "2 file(s) under wiki/ skipped from listing" in out
    assert "guard_skipped=2" in out
    shelf = wiki_mod.shelf_list()
    assert shelf["unlisted_count"] == 2 and shelf["guard_skipped_count"] == 2


def test_unlisted_off_grammar_files_are_reported_and_unreadable_folder_reports_read_error(world, capsys):
    from orion.dig import wiki as wiki_mod

    assert run(capsys, "wiki", "write", "legal/page", "Legal", "Ok.")[0] == 0
    (wiki_dir(world) / "UpperFolder").mkdir()
    (wiki_dir(world) / "UpperFolder" / "a.md").write_text("wiki:a v1 turn:t written:2026-12-28T01:00:00Z\nA\nBody.\n", encoding="utf-8")
    (wiki_dir(world) / "under_score").mkdir()
    (wiki_dir(world) / "under_score" / "b.md").write_text("wiki:b v1 turn:t written:2026-12-28T01:00:00Z\nB\nBody.\n", encoding="utf-8")
    deep5 = wiki_dir(world) / "a" / "b" / "c" / "d"
    deep5.mkdir(parents=True)
    (deep5 / "e.md").write_text("wiki:e v1 turn:t written:2026-12-28T01:00:00Z\nE\nBody.\n", encoding="utf-8")

    code, out, err = run(capsys, "wiki")
    assert code == 0, err
    assert "3 file(s) under wiki/ skipped from listing" in out
    assert wiki_mod.shelf_list()["unlisted_count"] == 3

    # Unreadable nested folder reports unreadable, NOT "no wiki page".
    locked = wiki_dir(world) / "legal"
    locked.chmod(0o000)
    try:
        code, _, err = run(capsys, "wiki", "history", "legal/page")
        assert code != 0 and "unreadable" in err and "no wiki page" not in err
        code, _, err = run(capsys, "wiki", "legal/page")
        assert code != 0 and "unreadable" in err and "no wiki page" not in err
        assert wiki_mod.find_ref("legal/page@1") == ("page:legal/page@1", "could_not_check")
    finally:
        locked.chmod(0o755)
