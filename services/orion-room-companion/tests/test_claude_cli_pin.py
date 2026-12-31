"""The image installs one exact Claude CLI version (issue #5243).

An unpinned install can land a CLI that ignores a changed system prompt on a resumed session.
"""

import re
from pathlib import Path


def test_dockerfile_pins_an_exact_claude_cli_version() -> None:
    text = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")
    commands = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    installs = re.findall(r"@anthropic-ai/claude-code(\S*)", commands)
    assert installs, "the Dockerfile no longer installs the Claude CLI"
    assert all(re.fullmatch(r"@\d+\.\d+\.\d+", version) for version in installs), installs
