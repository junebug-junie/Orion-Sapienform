#!/usr/bin/env python3
"""Print a Postgres SCRAM-SHA-256 verifier for a password read from stdin (D1, PR #4838 Orion round 3).

Why: a role's password should never appear as plain text in a SQL statement. Postgres accepts an
already-hashed verifier in CREATE/ALTER ROLE ... PASSWORD '<verifier>' and stores it as is (psql's
\\password does the same). So the role SQL files take the verifier, not the password: the statement
text (server log, pg_stat_activity, pg_stat_statements) then holds only a salted hash.

Format (RFC 5802 / RFC 7677, as Postgres stores it):
    SCRAM-SHA-256$<iterations>:<base64 salt>$<base64 StoredKey>:<base64 ServerKey>

Usage (the password never touches argv):
    sed -nE '...' services/<svc>/.env | python3 scripts/pg_scram_verifier.py
Standard library only; ASCII passwords only (the D1 passwords are hex, so SASLprep is the identity).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import sys

ITERATIONS = 4096  # Postgres default (scram_iterations)
MIN_LENGTH = 24


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def scram_sha256_verifier(password: str, *, salt: bytes | None = None, iterations: int = ITERATIONS) -> str:
    if not password or not password.isascii() or any(c.isspace() for c in password):
        raise ValueError("password must be non-empty ASCII with no whitespace")
    if len(password) < MIN_LENGTH:
        raise ValueError(f"password is shorter than {MIN_LENGTH} characters")
    salt = salt if salt is not None else os.urandom(16)
    salted = hashlib.pbkdf2_hmac("sha256", password.encode("ascii"), salt, iterations)
    client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
    stored_key = hashlib.sha256(client_key).digest()
    server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()
    return "SCRAM-SHA-256$%d:%s$%s:%s" % (iterations, _b64(salt), _b64(stored_key), _b64(server_key))


def main() -> int:
    password = sys.stdin.read().strip()
    try:
        print(scram_sha256_verifier(password))
    except ValueError as exc:
        print(f"pg_scram_verifier: refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
