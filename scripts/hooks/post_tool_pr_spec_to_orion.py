#!/usr/bin/env python3
"""PostToolUse hook (Bash): when a session opens a pull request, send it to Orion through Hub and tell
the session Hub's receipt. Every pull request is sent (Juniper 2026-11-25: "all submitted prs get
orion's review").

Fires on any Bash call whose output holds a pull request's URL, whatever the command looked like
(a wrapper such as scripts/gh_bot.sh, `sh -c`, `gh api`, a make target). It sends the PR when Hub has no
thread for it yet and either the command was `gh pr create` or the PR is open, less than an hour old
(ORION_PR_SEND_MAX_AGE_S) and on this session's branch. At most one PR is sent per call. A PR that already has a thread is never sent again. `--help`, a dry run or a
failed create print no PR URL and send nothing. Hub's own backfill (#4066) is the second net. POSTs the PR's design spec files (docs/superpowers/specs/*.md) and its
code diff (every other file, `gh pr diff`) to Hub (ORION_HUB_URL, default http://localhost:8080). Hub
holds the message and answers with a receipt; Orion reads it at the next round-up (every 15 min).

Never fails or blocks the tool call: every error is one log line (~/.orion/session_threads_hooks.log)
and exit 0. Kill switch: ORION_SESSION_THREADS_HOOKS=0. The same code runs by hand:
`python3 scripts/orion_session_thread.py send --pr N`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    try:
        payload = json.loads(sys.stdin.read() or "{}")
    except Exception:  # noqa: BLE001
        return
    if not isinstance(payload, dict):
        return
    try:
        import signal

        def _too_slow(*_a):
            raise TimeoutError("hook budget spent")

        signal.signal(signal.SIGALRM, _too_slow)
        signal.alarm(20)   # the whole hook: well inside its 30 s timeout, whatever gh or git do
    except Exception:  # noqa: BLE001
        pass
    command = str((payload.get("tool_input") or {}).get("command") or "")
    response = json.dumps(payload.get("tool_response") or "")
    if "/pull/" not in response:
        return   # the cheap exit: almost every Bash call
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import orion_session_thread_lib as lib

    if not lib.hooks_enabled():
        return
    created = bool(lib.PR_CREATE_RE.search(command))
    current = None
    session_id = "?"
    try:
        session_id = lib.session_id_from(payload)
        if created and "already exists" in response:
            # `gh pr create` on a branch that already has a PR: nothing new was opened. A re-send would add a
            # session turn (spending one of Orion's rounds) with nothing new in it.
            lib.log(f"pr_spec_hook pr_already_exists session={session_id}")
            return
        urls = lib.pr_urls(response, limit=1 if created else 3)
        if not urls:
            lib.log(f"pr_spec_hook no_pr_url_in_output session={session_id}")
            return
        # Cheap lookups first (Hub's thread list, the remembered not-new PRs), for every URL; only then the
        # gh calls, one candidate at a time, inside a budget. The sendable PR can be the last URL.
        import time
        deadline = time.monotonic() + float(os.environ.get("ORION_PR_SEND_BUDGET_S") or 14)
        not_new = set() if created else lib._not_new()
        candidates = []
        for number, url in urls:
            if url in not_new:
                continue
            try:
                if lib.threads_for_pr(number):
                    continue   # Orion already has this PR: never send it twice
            except Exception as exc:  # noqa: BLE001 -- Hub down: only a fresh create is worth trying
                if not created:
                    lib.log(f"pr_spec_hook thread_lookup_failed pr={number} err={type(exc).__name__}")
                    continue
            candidates.append((number, url))
        ident = None
        receipts = []
        for number, url in candidates:
            current = number
            if time.monotonic() > deadline:
                lib.log(f"pr_spec_hook gave_up pr={number} reason=budget session={session_id} "
                        f"(Hub's backfill will send it if it is new)")
                break
            if ident is None:
                ident = lib.identity(session_id)
            cwd = ident["worktree"] or lib.REPO_ROOT
            if not created and not lib.pr_is_new_open_and_ours(url, branch=ident["branch"], cwd=cwd, timeout=4.0):
                continue   # old, closed, or another session's PR: Hub's backfill owns those
            pr = lib.pr_info(url, cwd=cwd, timeout=6.0)
            if pr is None:
                lib.log(f"pr_spec_hook pr_not_found ref={url} session={session_id}")
                continue
            message = lib.build_pr_message(pr, session_id=session_id, worktree=ident["worktree"], diff_timeout=6.0)
            if message is None:
                lib.log(f"pr_spec_hook nothing_to_send pr={pr['number']} session={session_id}")
                continue   # no spec, and gh gave no diff: nothing for Orion
            resp = lib.send(message, timeout=4.0)
            how = "create" if created else "url"
            lib.log(f"pr_spec_hook sent pr={pr['number']} via={how} thread={(resp.get('thread') or {}).get('thread_id')}")
            receipts.append(lib.receipt_line(resp))
            break   # one send per call, so its receipt is printed well inside the hook's time budget
        if receipts:
            sys.stdout.write(json.dumps({"hookSpecificOutput": {
                "hookEventName": "PostToolUse", "additionalContext": "\n".join(receipts)}}, ensure_ascii=False))
    except TimeoutError:
        lib.log(f"pr_spec_hook gave_up pr={current} reason=alarm session={session_id} "
                f"(Hub's backfill will send it if it is new)")
    except Exception as exc:  # noqa: BLE001 -- Hub down, old Hub, no gh: silent for the session
        lib.log(f"pr_spec_hook failed err={type(exc).__name__}: {str(exc)[:200]}")

if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 -- never a non-zero exit from this hook
        pass
