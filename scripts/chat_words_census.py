#!/usr/bin/env python3
"""Count how much of Juniper's chat stands word for word in files of this repo. Read-only; counts, never words.

The check is the one that guards Orion's public GitHub writing (orion/memory/mesh_edge.py, the chat part):
her messages, pasted texts and chat topics are loaded from the database, and a file matches when it holds
a whole sentence of hers (8 words or more), 8 of her words in a row, or a whole chat topic of 3 words or
more. Reworded and shorter text is not found, so a zero means "nothing word for word", not "nothing private".
A count is a lower bound for one file: runs of words from one source count once, and not at all when a
whole sentence from that source is there too.

This is a measurement, not a gate: it exits 0 whatever it finds, and nothing in CI runs it against the
database. Matches are not all private: engineering talk and plain greetings count too.

    ORION_MESH_EDGE_PG_DSN=... python scripts/chat_words_census.py                  # every tracked file
    ORION_MESH_EDGE_PG_DSN=... python scripts/chat_words_census.py --files list.txt # one path per line, - = stdin

A common line she once pasted can hide the rest: --skip-phrase "orion-athena-sql-db" also prints how many files
match on other words too. The database address is read from the environment only (any key in mesh_edge.DSN_ENV_KEYS), so it never
stands in a process list. A public report gets the totals (--totals), not the list of files: the list says
where to look. --show-words prints the matched words, on a terminal only; it refuses a pipe or a file.

Exit 0 = counted, 2 = not counted (no database, chat not readable, runs of words switched off, or
--show-words without a terminal).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orion.memory.mesh_edge import DSN_ENV_KEYS, MeshEdgeUnavailable, fold_words, load_guard, normalize  # noqa: E402
from scripts.check_personal_terms import MAX_BYTES, tracked_files  # noqa: E402

SOURCES = (("chat_message", "messages"), ("chat_paste", "pastes"), ("chat_topic", "topics"))


def read_text(path: Path) -> tuple[str | None, str]:
    """(text, "") or (None, why it was not read)."""
    try:
        if not path.is_file():
            return None, "missing"
        if path.stat().st_size > MAX_BYTES:
            return None, "too_big"
        data = path.read_bytes()
    except OSError:
        return None, "unreadable"
    return (None, "binary") if b"\0" in data[:8192] else (data.decode("utf-8", "replace"), "")


def count(chat, text: str) -> Counter:
    """Matches per source. A whole sentence is one match; a source seen only in runs of words is one match."""
    return Counter(hit.source for hit in chat.find(text))


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--files", help="file with one path per line, or - for stdin (default: every tracked file)")
    ap.add_argument("--totals", action="store_true", help="leave the per-file lines out")
    ap.add_argument("--skip-phrase", default="", help="also count the files that match on anything else than this phrase")
    ap.add_argument("--show-words", action="store_true", help="also print the matched words; terminal only")
    args = ap.parse_args(argv)
    if args.show_words and not sys.stdout.isatty():
        print("refused: --show-words prints private words, so it writes to a terminal only", file=sys.stderr)
        return 2
    try:
        guard = load_guard()
    except MeshEdgeUnavailable as exc:
        print(f"not counted: {exc} (set one of {', '.join(DSN_ENV_KEYS)})", file=sys.stderr)
        return 2
    if guard.chat is None or guard.chat_unread:
        print(f"not counted: {guard.chat_unread or 'chat words not loaded'}", file=sys.stderr)
        return 2
    chat = guard.chat
    if not chat.shingle_n:
        print("not counted: runs of words are switched off (run length 0), so only whole sentences would be found",
              file=sys.stderr)
        return 2

    if args.files:
        listed = sys.stdin.read() if args.files == "-" else Path(args.files).read_text(encoding="utf-8")
        files = list(dict.fromkeys(line.strip() for line in listed.splitlines() if line.strip()))
    else:
        files = tracked_files(root)

    print(f"time {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}  commit {_git(root, 'rev-parse', 'HEAD')}"
          f"{' + uncommitted changes' if _git(root, 'status', '--porcelain') else ''}")
    print(f"chat rows {chat.source_rows}  phrases {len(chat.phrases)}  runs {len(chat.shingles)}  "
          f"run length {chat.shingle_n} words")
    skip = " ".join(fold_words(normalize(args.skip_phrase)))
    total, files_with, not_read = Counter(), Counter(), Counter()
    for rel in files:
        text, why = read_text(root / rel)
        if text is None:
            not_read[why] += 1
            continue
        found = count(chat, text)
        if not found:
            continue
        total += found
        files_with.update(found.keys())
        files_with["any"] += 1
        if skip and any(skip not in words for words in chat.quoted(text, limit=10**6)):
            files_with["other"] += 1
        if not args.totals:
            print(f"{rel}: " + "  ".join(f"{label} {found[src]}" for src, label in SOURCES if found[src]))
        if args.show_words:
            for words in chat.quoted(text, limit=1000):
                print(f"    {words}")
    print(f"files {len(files)}  read {len(files) - sum(not_read.values())}  "
          f"not read {', '.join(f'{k} {n}' for k, n in sorted(not_read.items())) or 0}  with a match {files_with['any']}")
    if skip:
        print(f"with a match on other words than \"{skip}\": {files_with['other']} files")
    for src, label in SOURCES:
        print(f"{label}: {total[src]} matches in {files_with[src]} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
