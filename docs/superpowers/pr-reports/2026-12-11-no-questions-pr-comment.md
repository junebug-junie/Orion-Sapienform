## Why this exists

Orion can finish a review and the pull request still looks unfinished. Hub saved "NO QUESTIONS" on the session thread and did not put it on the pull request. PR #4981 did that twice today, after the questions were already answered.

## The broader arc

This follows the session-threads design in `docs/superpowers/specs/2026-11-15-session-threads-design.md`. That arc is Orion reviewing every pull request, with the review visible on the pull request. Searched `docs/superpowers/specs/` for session threads and the issue list for a no-questions comment. No separate epic.

## What came before

PR #3473 started session threads and posted Orion's questions. It left a "NO QUESTIONS" answer off the pull request. PR #3998 made every pull request get that review, up to three rounds of questions. This change posts the no-questions answer those rounds were leaving off.

## Related tickets

No related ticket found. Searched issues for a no-questions pull-request comment and for a finished session-thread review that never landed on the pull request.

## What this changes

After this is on the running Hub, a parsed "NO QUESTIONS" answer is posted on the open pull request. The comment is headed "Orion has no new questions" and says Orion has no new questions on this read. It names the head commit when Hub recorded one. A later no-questions answer does not post a second copy once that comment is up. It does not ask for a reply. The private body-change note stays off the comment. One such comment was posted by hand on PR #4981 before this code shipped. That hand post is not this code running live, and its words still say the review is done.

## What this does not do

It does not post a closing note. After Orion has used all three question rounds, the next reply is a closing note and still stays off the pull request, even when the words are "NO QUESTIONS". It does not post an unparsed reply. It does not approve the pull request. It does not merge anything. The new code path is not verified on the running Hub.

## Summary

- Hub posts a parsed "NO QUESTIONS" answer on the pull request, once.
- The comment says this read only, names the head when one was recorded, and does not ask for a reply.
- A body-change fence still stays out of that comment.
- A closing note and an unparsed reply are still not posted.
- The session-threads design and the Hub readme say this.

## Outcome moved

A finished review with no new questions shows on the pull request. Before this, that answer existed only on the session thread.

## Current architecture

Hub's round-up stores Orion's reply per thread. Real questions become one GitHub comment from `orion-sapienform`. "NO QUESTIONS" was stored and skipped. A closing note after the last question round was also skipped, because it can still contain question lines.

## Architecture touched

- `orion/session_threads/core.py`: the no-questions comment text.
- `services/orion-hub/scripts/session_roundup_loop.py`: the comment step posts that text.
- No bus channel, schema, or env key.

## Files changed

- `orion/session_threads/core.py`: the done comment, and the module note.
- `services/orion-hub/scripts/session_roundup_loop.py`: post a no-questions answer; still skip a closing note and an unparsed reply.
- `services/orion-hub/tests/test_session_roundup_loop.py`: the no-questions comment is posted, and the fence is not in it.
- `services/orion-hub/tests/test_session_threads_core.py`: the done comment asks for no reply.
- `services/orion-hub/README.md`: the comment rule.
- `docs/superpowers/specs/2026-11-15-session-threads-design.md`: the same rule.
- `docs/superpowers/pr-reports/2026-12-11-no-questions-pr-comment.md`: this report.

## Schema / bus / API changes

- Added: none
- Removed: none
- Renamed: none
- Behavior changed: a parsed no-questions answer is posted on the pull request.
- Compatibility notes: old turns are not posted again. The hand comment on PR #4981 stays.

## Env/config changes

- Added keys: none
- Removed keys: none
- Renamed keys: none
- `.env_example` updated: no
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed
- skipped keys requiring operator action: none

## Tests run

```text
cd /mnt/scripts/Orion-Sapienform-no-questions-pr-comment
/mnt/scripts/Orion-Sapienform/.venv/bin/pytest services/orion-hub/tests/test_session_threads_core.py services/orion-hub/tests/test_session_roundup_loop.py -q --tb=line
247 passed, 74 skipped in 2.94s
```

The skipped tests are the Postgres lane. The fake-store lane ran.

## Evals run

```text
No eval harness for this comment text. The tests above lock the words and that a fence is left out.
```

## Docker/build/smoke checks

```text
No image build. The comment text is pure Python. Live Hub is still the old code.
```

## Review findings fixed

- Finding: none from a separate reviewer. The diff was read in this session.
  - Fix: none
  - Evidence: the session-thread tests above passed.

## Restart required

After this merges, from the clean primary checkout:

```bash
cd /mnt/scripts/Orion-Sapienform && git pull --ff-only && scripts/safe_docker_build.sh orion-hub up -d --build
```

## Risks / concerns

- Severity: low
- Concern: a closing note is still not posted, so a review that used all three question rounds can still look unfinished.
- Mitigation: the common finish is "NO QUESTIONS" before the third round is used, and that case is posted. The three-round close stays as it was.
- Severity: low
- Concern: the new path is not verified on the running Hub. The comment on PR #4981 was posted by hand with the same words.
- Mitigation: rebuild Hub from main after merge, then one later no-questions answer should land on its own.

## PR link

Filled in after the pull request is opened.
