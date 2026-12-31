"""scripts/pg_scram_verifier.py: the role SQL gets a SCRAM verifier, never the password (PR #4838 round 3)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import pg_scram_verifier as v  # noqa: E402

PW = "0123456789abcdef0123456789abcdef"


def test_verifier_shape_and_math() -> None:
    salt = b"\x01" * 16
    out = v.scram_sha256_verifier(PW, salt=salt)
    head, keys = out.split("$", 1)[1].split("$")
    iterations, salt_b64 = head.split(":")
    stored_b64, server_b64 = keys.split(":")
    assert out.startswith("SCRAM-SHA-256$4096:") and int(iterations) == 4096
    assert base64.b64decode(salt_b64) == salt
    salted = hashlib.pbkdf2_hmac("sha256", PW.encode(), salt, 4096)
    client = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
    assert base64.b64decode(stored_b64) == hashlib.sha256(client).digest()
    assert base64.b64decode(server_b64) == hmac.new(salted, b"Server Key", hashlib.sha256).digest()
    assert PW not in out


def test_a_fresh_salt_each_time() -> None:
    assert v.scram_sha256_verifier(PW) != v.scram_sha256_verifier(PW)


@pytest.mark.parametrize("bad", ["", "short", "has space 0123456789abcdef", "pässwörd0123456789abcdefgh"])
def test_refuses_empty_short_or_non_ascii(bad: str) -> None:
    with pytest.raises(ValueError):
        v.scram_sha256_verifier(bad)


def test_cli_reads_stdin_and_refuses_empty() -> None:
    ok = subprocess.run([sys.executable, str(REPO / "scripts/pg_scram_verifier.py")], input=PW + "\n",
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.startswith("SCRAM-SHA-256$") and PW not in ok.stdout
    bad = subprocess.run([sys.executable, str(REPO / "scripts/pg_scram_verifier.py")], input="",
                         capture_output=True, text=True)
    assert bad.returncode == 2 and bad.stdout == ""
