"""scripts/chat_words_census.py counts chat words in files and never prints them. All text here is made up."""
from __future__ import annotations

import subprocess
import types

import pytest

from orion.memory.mesh_edge import MeshEdgeUnavailable, chat_guard
from scripts import chat_words_census as census

MESSAGES = [
    "ok so. my cousin is moving to Quillville next week and I am dreading the whole drive",
    "The kettle on the third floor whistles in B flat every single morning.",
    "pasted log line about a purple wombat riding the slow ferry home again " * 60,
]
TOPICS = ["the drive to Quillville"]
ONE = "She wrote: my cousin is moving to Quillville next week, so be kind.\n"
TWO = f"{MESSAGES[1]}\nIt came up around the drive to Quillville.\nA purple wombat riding the slow ferry home again.\n"


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    for name, body in {"one.md": ONE, "two.py": TWO, "clean.md": "My cousin moved. The kettle is loud.\n"}.items():
        (tmp_path / name).write_text(body)
    (tmp_path / "pic.bin").write_bytes(b"\0\1" + ONE.encode())
    (tmp_path / "untracked.md").write_text(ONE)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "one.md", "two.py", "clean.md", "pic.bin"], check=True)
    subprocess.run([*git, "commit", "-qm", "x"], check=True)
    monkeypatch.setattr(census, "load_guard",
                        lambda: types.SimpleNamespace(chat=chat_guard(MESSAGES, TOPICS), chat_unread=""))
    return tmp_path


def words_in(out: str) -> list[str]:
    return [w for w in ("cousin", "uillville", "kettle", "wombat", "whistles") if w in out]


def test_every_tracked_file_is_counted_and_no_word_is_printed(repo, capsys):
    assert census.main([], root=repo) == 0
    got = capsys.readouterr()
    lines = got.out.splitlines()
    assert "one.md: messages 1" in lines
    assert "two.py: messages 1  pastes 1  topics 1" in lines
    assert not any(line.startswith(("clean.md", "untracked.md", "pic.bin")) for line in lines)
    assert "files 4  read 3  not read binary 1  with a match 2" in lines
    assert "messages: 2 matches in 2 files" in lines and "topics: 1 matches in 1 files" in lines
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert f"commit {head} + uncommitted changes" in lines[0]
    assert "chat rows 3" in lines[1] and "run length 8 words" in lines[1]
    assert not words_in(got.out + got.err)


def test_a_file_list_counts_only_those_files_and_says_what_is_missing(repo, tmp_path, capsys):
    (tmp_path / "list.txt").write_text("one.md\n\none.md\ngone.md\n")
    assert census.main(["--files", str(tmp_path / "list.txt")], root=repo) == 0
    out = capsys.readouterr().out
    assert "files 2  read 1  not read missing 1  with a match 1" in out and "two.py" not in out


def test_totals_leaves_the_file_names_out(repo, capsys):
    assert census.main(["--totals"], root=repo) == 0
    out = capsys.readouterr().out
    assert "one.md" not in out and "messages: 2 matches in 2 files" in out


def test_a_skipped_phrase_leaves_the_files_that_match_on_something_else(repo, capsys):
    assert census.main(["--totals", "--skip-phrase", "Quillville next week"], root=repo) == 0
    out = capsys.readouterr().out
    assert "with a match 2" in out and 'with a match on other words than "quillville next week": 1 files' in out
    assert census.main(["--totals"], root=repo) == 0
    assert "other words" not in capsys.readouterr().out


def test_words_go_to_a_terminal_only(repo, capsys, monkeypatch):
    assert census.main(["--show-words"], root=repo) == 2
    got = capsys.readouterr()
    assert got.out == "" and "terminal only" in got.err
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    assert census.main(["--show-words"], root=repo) == 0
    assert words_in(capsys.readouterr().out)


@pytest.mark.parametrize("guard", [
    MeshEdgeUnavailable("no database DSN for the mesh-edge check"),
    types.SimpleNamespace(chat=None, chat_unread="chat words not read: OperationalError"),
    types.SimpleNamespace(chat=types.SimpleNamespace(shingle_n=0), chat_unread=""),
])
def test_chat_that_cannot_be_read_is_not_a_zero(repo, capsys, monkeypatch, guard):
    def load():
        if isinstance(guard, Exception):
            raise guard
        return guard

    monkeypatch.setattr(census, "load_guard", load)
    assert census.main([], root=repo) == 2
    got = capsys.readouterr()
    assert got.out == "" and got.err.startswith("not counted: ")
