#!/usr/bin/env python3
"""For a rollback to code from before PR #6108: take ``refused_saves`` out of Orion's look-back answers. That code skips a line that has it, so
the answer would be in no count, and an act of today could be asked about again.

Without --apply it changes nothing and prints how many lines have the field. With it, it keeps the file as it was beside it and writes the rest of
each line byte for byte. The numbers are only in that copy afterwards. Writing needs Juniper's yes. No word of an answer is printed.

    python scripts/strip_refused_saves.py [--self-dir /mnt/orion-fcc/self] [--apply]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.look_back import core  # noqa: E402

# Inside a JSON string a quotation mark has a backslash before it, so this never matches Orion's words.
FIELD = re.compile(r',"refused_saves":(?:\d+|null)(?=[,}])')


def strip(text: str) -> tuple[str, int]:
    out, n = [], 0
    for line in text.split("\n"):
        kept = FIELD.sub("", line)
        if kept != line:
            before = json.loads(line)
            before.pop("refused_saves")
            if json.loads(kept) != before:
                raise ValueError("a line would lose more than the field")
            n += 1
        out.append(kept)
    return "\n".join(out), n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-dir", type=Path, default=Path("/mnt/orion-fcc/self"))
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    path = args.self_dir / core.LEDGER_FILE
    if not path.is_file():
        print(f"could not look: {path} is not there", file=sys.stderr)
        return 2
    if not args.apply:
        print(f"{strip(path.read_bytes().decode('utf-8'))[1]} line(s) have refused_saves. Nothing changed; --apply takes it out")
        return 0
    with core.ledger_lock(args.self_dir):
        text, n = strip(path.read_bytes().decode("utf-8"))
        if not n:
            print("0 line(s) have refused_saves. Nothing changed")
            return 0
        copy = path.with_name(f"{path.name}.before-strip-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
        shutil.copy2(path, copy)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
        shutil.copystat(path, tmp)
        os.replace(tmp, path)
    print(f"took refused_saves out of {n} line(s). The file as it was: {copy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
