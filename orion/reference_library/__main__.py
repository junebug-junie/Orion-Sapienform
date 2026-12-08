"""Load the shelf from ``REFERENCE_LIBRARY_ROOT`` and store a Postgres copy.

Search itself reads that directory. This command checks the root, prints how
many documents and passages it holds, and replaces changed rows in the shelf
copy. It does not write memory. A missing database prints ``copy not stored``.
The printed count is still the directory.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from orion.reference_library.shelf import ShelfError, forbidden_roots, library_gate, load_shelf
from orion.reference_library.store import copy_shelf, live_connect


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "orion").is_dir() and (parent / "services").is_dir():
            return parent
    raise ShelfError("could not find the repo root")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args != ["ingest"]:
        print("usage: python -P -m orion.reference_library ingest", file=sys.stderr)
        return 2
    ok, reason = library_gate(dict(os.environ))
    if not ok:
        print(f"library: unavailable ({reason})")
        return 0
    root = Path(os.environ["REFERENCE_LIBRARY_ROOT"])
    try:
        documents, passages = load_shelf(root, forbidden_roots(_repo_root(), Path.home()))
    except ShelfError as exc:
        print(f"library: {exc}", file=sys.stderr)
        return 1
    status = copy_shelf(
        documents,
        passages,
        dsn=os.environ.get("REFERENCE_LIBRARY_DSN"),
        connect=live_connect,
    )
    copy = "copy stored" if status == "stored" else "copy not stored"
    print(
        f"library: {len(documents)} document(s), {len(passages)} passage(s), "
        f"{copy}, root {root.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
