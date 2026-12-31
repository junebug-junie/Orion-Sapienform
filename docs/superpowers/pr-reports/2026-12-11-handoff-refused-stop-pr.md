## Why this exists

A handoff that the control plane refuses was easy to miss, and a stuck follow-up session blocked every later handoff. The reason showed up in Prime's digest, not on the session's star on the map. The only way to clear a stuck follow-up was a raw tmux kill printed in the error. The map read is in `orion/dev_universe/snapshot.py`. The stop command is in `orion/dev_universe/control/server.py`.

## The broader arc

The Claude universe design (`docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`): a map of Juniper's Claude sessions, short-lived workers that hand off, and a Prime seat that watches them. This pull request finishes the handoff-refusal gap left after the guards in PR #4896.

## What came before

PR #4807 added handoffs, parked ideas, and the Prime seat. PR #4896 refused a second live follow-up, refused a handoff into an old worktree, logged `handoff_refused`, and stopped the handoff note after a success. This pull request shows that refusal on the map and adds a command to stop the stuck follow-up.

## Related tickets

- A refused handoff does not show on the map, and nothing but a raw tmux kill stops a stuck follow-up session: issue #4923 (this closes it).
- The guards that log a refusal and silence the handoff note shipped in PR #4896, which closed issue #4880.
- Live checks that a real Claude session shows the handoff note and lands on the map are still open: issue #4826 (this does not do them).
- The map and control plane keep old code until someone reruns the install script by hand: issue #4915 (still open; this does not restart them).

## What this changes

On the map, the session you click shows the refusal reason, and the command to stop the stuck follow-up. `scripts/universe handoff stop` kills that follow-up and turns the handoff note back on for the original session. Only Juniper, or that same session, can run it. The Prime seat cannot. This only affects Juniper's coding tools, not Orion.

## What this does not do

It does not add a button on the map. The star shows the command; the map server still refuses a post that would stop a session. It does not restart the live map or the control plane. It does not run the live Claude checks in issue #4826. It is not verified on the running system until it merges and `orion/dev_universe/systemd/install.sh` runs from the main checkout.

## Summary

- The snapshot reads `handoff_refused` and puts the latest reason on that session only. A later successful handoff, or a stop, clears it. The reason is not stored on the cached session record.
- The session panel prints the reason and `scripts/universe handoff stop --session <id>`.
- `POST /handoffs/stop` kills every live follow-up tmux for that session, deletes `budget/<session>.handed_off`, and logs `successor_stopped`. The class is `execute`, so Prime is refused.
- The old refusal text still includes the capture-pane and kill-server lines, and now also names `scripts/universe handoff stop`.
- `scripts/universe handoff stop` posts that route and prints that the handoff note will show again.

## Outcome moved

A refused handoff is visible on the predecessor's star without a Prime seat running. A stuck follow-up can be stopped with one command, and the handoff note comes back.

## Current architecture

The control plane on 127.0.0.1:8791 logs a refusal as `handoff_refused` and shows it in Prime's digest. The map snapshot kept only `handoff`, `session_bound`, and tangent lines, so a refusal never became part of a session. One live follow-up per session was already enforced. After a successful handoff, `budget/<session>.handed_off` stopped the nudge even if that follow-up was later killed by hand.

## Architecture touched

- `orion/dev_universe/snapshot.py`: map read of the coordination log.
- `orion/dev_universe/control/server.py`: `POST /handoffs/stop`.
- `orion/dev_universe/control/cli.py` and `scripts/universe`: `handoff stop`.
- `orion/dev_universe/static/universe.js`: session panel text.
- No bus channel, schema registry, service, or env file.

## Files changed

- `orion/dev_universe/snapshot.py`: read refusals and stops; attach `handoff_refused` on the session output only.
- `orion/dev_universe/static/universe.js`: show the reason and the stop command on the session star.
- `orion/dev_universe/static/universe-core.test.js`: the session node keeps that field.
- `orion/dev_universe/control/server.py`: stop the live follow-up, clear the nudge marker, keep the old refusal lines.
- `orion/dev_universe/control/cli.py`: `handoff stop`.
- `scripts/universe`: mention the new command.
- `orion/dev_universe/README.md`: the command and what the map shows.
- `orion/dev_universe/tests/test_snapshot.py`: the reason is on the predecessor until a stop or a later handoff.
- `orion/dev_universe/tests/test_control_server.py`: stop kills the tmux, the nudge returns, Prime and another session are refused.
- `orion/dev_universe/tests/test_serve.py`: the map still does not proxy a post to `/control/handoffs/stop`.

## Schema / bus / API changes

- Added: snapshot key `handoff_refused` on a session, only while a refusal is current. Log kind `successor_stopped`. Route `POST /handoffs/stop`. CLI `handoff stop`.
- Removed: none.
- Renamed: none.
- Behavior changed: the 409 for a live follow-up also names `scripts/universe handoff stop`. Stopping deletes the handed-off marker so the budget hook can nudge again.
- Compatibility notes: snapshot schema stays `orion.dev_universe.snapshot.v1`. The new key is additive. It is not a field on the cached session record.

## Env/config changes

- Added keys: none.
- Removed keys: none.
- Renamed keys: none.
- `.env_example` updated: no.
- local `.env` synced with `python scripts/sync_local_env_from_example.py`: not needed.
- skipped keys requiring operator action: none.

## Tests run

```text
PYTHONPATH=. /mnt/scripts/Orion-Sapienform/.venv/bin/python -m pytest -q \
  orion/dev_universe/tests/test_snapshot.py \
  orion/dev_universe/tests/test_control_server.py \
  orion/dev_universe/tests/test_serve.py
91 passed in 5.63s on test_control_server.py and test_snapshot.py after Orion's review.
116 passed in 6.01s on the first run, including test_serve.py.

node --check orion/dev_universe/static/universe.js
node --test orion/dev_universe/static/universe-core.test.js
22 passed
```

## Evals run

```text
Not run. orion/dev_universe/evals/handoff_live_smoke.py and run_handoff_eval.py need a live Claude session. The weekly Claude limit is in effect until Dec 15, 2026, 03:00 UTC. The new behavior is covered by the unit tests above.
```

## Docker/build/smoke checks

```text
No Docker build. The map and the control plane are host user services. They were not restarted.
```

## Review findings fixed

- Finding: a follow-up killed by hand left the refusal on the star, and `handoff stop` returned 409, so the command on the star could not clear it. The refusal text also said the tmux "still runs" with no new check.
  - Fix: the refusal text no longer claims the tmux is still up. `handoff stop` clears the star and the note when the follow-up is already gone.
  - Evidence: `test_a_hand_killed_successor_still_clears_the_star_and_the_note`.
- Finding: the first failed kill aborted the stop, left earlier tmux dead, and did not say so. The reply still promised the note was back when the marker unlink failed.
  - Fix: every live follow-up is attempted. If any remain, the marker and the star stay, and the stop returns 502. `nudge` is true only when the marker is gone, and the command prints that.
  - Evidence: `test_a_partial_stop_leaves_the_marker_and_the_star`, `test_the_nudge_flag_is_false_when_the_marker_cannot_be_removed`.
- Finding: no test tied the server's refusal fields to the snapshot.
  - Fix: the hand-killed test builds the snapshot from the same log the server wrote and checks the reason matches.
  - Evidence: `test_a_hand_killed_successor_still_clears_the_star_and_the_note`.
- Finding: a partial stop named the failure only in a short error string, and the kills that had already worked were not recorded. The stop also copied pane text into the reply, which would land in the predecessor's transcript.
  - Fix: a partial stop returns `stopped` and `failed` and logs `successor_stop_partial`. It does not log `successor_stopped`, so the star stays. The reply has no pane text. When the follow-up has a session id, the reply includes `claude --resume`.
  - Evidence: `test_a_partial_stop_leaves_the_marker_and_the_star` and `test_stopping_a_live_successor_kills_it_and_the_nudge_returns`.
- Finding: on that 502 the command printed only the error string. The successors that had already died, and their resume lines, stayed in the JSON. The line for a follow-up that never finished starting had no test.
  - Fix: `handoff stop` prints the stopped list, the resume lines, and the failed list, and says the note stays off while a successor is still up. A follow-up with no session id prints that there is nothing to resume.
  - Evidence: `test_a_partial_stop_prints_what_stopped_and_what_is_still_up`, `test_cli_handoff_stop_posts_execute`.
- Finding: CI failed `test_overlapping_resume_claim_starts_claude_once`. A 0.2 s pause let the first resume finish before the second process started, so both started Claude. This is the tmux wrapper test, not the handoff change.
  - Fix: the test holds the winner until the other process has lost the lock, then lets it continue.
  - Evidence: `test_overlapping_resume_claim_starts_claude_once`.

## Restart required

After merge, from the primary main checkout at `/mnt/scripts/Orion-Sapienform` (not from this worktree):

```bash
orion/dev_universe/systemd/install.sh
```

Until that runs, the live map and control plane keep the old code. `--check` changes nothing.

## Risks / concerns

- Severity: low for the code, high for "is it live".
- Concern: the running services will not show a refusal or accept `handoff stop` until the install script runs. issue #4915 is that gap. issue #4826 stays open.
- Mitigation: do not treat this pull request as live proof. Rerun the install script after merge, then look at a refused handoff on the map.

## PR link

https://github.com/junebug-junie/Orion-Sapienform/pull/4983

Fixes #4923
