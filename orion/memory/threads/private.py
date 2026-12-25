"""The one folder that holds real chat text from the replay. Outside the repo, readable by its owner only."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

FOLDER = Path.home() / ".orion" / "chat-threads-replay"
REPO = Path(__file__).resolve().parents[3]


def write_private(path: Path, text: str, folder: Path | None = None) -> Path:
    """Whole file or nothing, 0600 from the first byte, in folders that are 0700."""
    root = (folder or FOLDER).resolve()
    path = path.resolve()
    if root != path.parent and root not in path.parents:
        raise ValueError("private text is written only in the private folder")
    if root == REPO or REPO in root.parents:
        raise ValueError("private text is never written in the repo")
    for made in [p for p in reversed([path.parent, *path.parent.parents]) if p == root or root in p.parents]:
        made.mkdir(mode=0o700, exist_ok=True, parents=True)
        made.chmod(0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")      # mkstemp makes it 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
