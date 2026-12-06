"""Detect a real ``python -m orion.dig`` shell command (not quoted dig prose).

Lifted from ``orion.dig.digs`` so harness tool-trace code can reuse the same
rule without importing digs' organs/Postgres stack. ``digs`` re-exports these
names; keep the semantics identical.
"""
from __future__ import annotations

import re
import shlex
from typing import Any, Optional

# Text that looks like a dig invocation (fast prefilter).
DIG_RE = re.compile(r"(?<![\w.])-m\s+orion\.dig(?![\w.])")
# is_dig_command then asks the shell question: is `python ... -m orion.dig` a command the line runs, or only
# words inside a quoted string or a heredoc (a note written with printf/cat, live 2026-11-17)?
_PYTHON_RE = re.compile(r"(?:.*/)?python(?:\d+(?:\.\d+)*)?")
# A heredoc body, only when its terminator line exists (so `1 << shift` in Python code is not one).
_HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[^\n]*\n.*?\n\s*\2[ \t]*(?:\n|$)", re.S)
_SHELLS = frozenset({"bash", "sh", "zsh", "/bin/bash", "/bin/sh", "/usr/bin/bash", "/usr/bin/zsh"})
# What may stand before a command word: an operator, a keyword, or a wrapper (with its options and values).
_OPS = frozenset({";", "&", "&&", "|", "||", "|&", "(", ")", ";;", "!", "{", "do", "then", "else", "elif", "if",
                  "while", "until", "time"})
_WRAPPERS = frozenset({"env", "timeout", "nice", "nohup", "exec", "sudo", "command", "stdbuf", "ionice"})
_ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*", re.S)
_WRAPPER_ARG_RE = re.compile(r"-.*|\d+(?:\.\d+)?[smhd]?|[A-Z]+", re.S)  # `timeout -s KILL 120`, `nice -n 5`


def _command_position(tokens: list[str], i: int) -> bool:
    """Is tokens[i] a command word: first, after an operator/keyword, past assignments and wrappers?"""
    j = i - 1
    while j >= 0:
        tok = tokens[j]
        if _ASSIGN_RE.fullmatch(tok) or tok in _WRAPPERS:
            j -= 1
        elif _WRAPPER_ARG_RE.fullmatch(tok) and any(t in _WRAPPERS for t in tokens[max(0, j - 4):j]):
            j -= 1
        else:
            break
    return j < 0 or tokens[j] in _OPS or set(tokens[j]) <= set(";&|()")


def _invocation(tokens: list[str], depth: int) -> Optional[str]:
    for i, tok in enumerate(tokens):
        if not _command_position(tokens, i):
            continue
        if _PYTHON_RE.fullmatch(tok):
            j = i + 1
            while j < len(tokens) and tokens[j].startswith("-") and tokens[j] != "-m":
                j += 2 if tokens[j] in ("-X", "-W") else 1  # options that take a value
            if j + 1 < len(tokens) and tokens[j] == "-m" and tokens[j + 1] == "orion.dig":
                end = j + 2  # up to the next operator or redirection (`2>&1` lexes as 2 >& 1: drop the 2)
                while end < len(tokens) and not set(tokens[end]) <= set(";&|()<>"):
                    end += 1
                if end < len(tokens) and set(tokens[end]) & set("<>") and tokens[end - 1].isdigit() and end - 1 > j + 1:
                    end -= 1
                return shlex.join(tokens[i:end])
        # `bash -c "python -P -m orion.dig ..."` (or -lc) runs it too
        if depth < 2 and tok in _SHELLS:
            for k in range(i + 1, min(len(tokens) - 1, i + 4)):
                flag = tokens[k]
                if not flag.startswith("-") or flag.startswith("--"):
                    break
                if "c" in flag[1:]:
                    inner = dig_invocation(tokens[k + 1], depth + 1)
                    if inner:
                        return inner
                    break
    return None


def dig_invocation(command: Any, depth: int = 0) -> Optional[str]:
    """The ``python [opts] -m orion.dig ...`` command a shell line runs (re-quoted, up to the next operator), or
    None when the dig words only sit inside a quoted string (``printf '... python -P -m orion.dig help ...'``),
    a heredoc body, a comment, or after a non-command word (``echo python -P -m orion.dig ...``).

    Known misses (documented in tests): combined flags ``python -Pm orion.dig`` and a quoted module name."""
    if not isinstance(command, str) or DIG_RE.search(command) is None:
        return None
    text = _HEREDOC_RE.sub("\n", command).replace("\n", "\n;")  # a newline ends a command (and a comment)
    if DIG_RE.search(text) is None:
        return None
    try:
        lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>")
        lex.whitespace_split = True
        lex.commenters = "#"
        tokens = list(lex)
    except ValueError:  # unbalanced quotes: the shell would refuse it too
        return None
    return _invocation(tokens, depth)


def is_dig_command(command: Any) -> bool:
    return dig_invocation(command) is not None
