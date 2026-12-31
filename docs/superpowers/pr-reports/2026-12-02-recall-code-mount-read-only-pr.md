# Recall: read-only code mount, so the Docker door lets Orion look inside

## Summary

- Recall's code bind (`services/orion-recall/app` -> `/app/app`) is now read-only (`:ro`).
- Why: in the 2026-12-01 Docker door canary, the door refused all 3 of Orion's read-only looks into recall. The rule was `writable:/mnt/scripts/.../orion-recall/app`: a turn inside a container that can write host code could change code the host runs. Recall only reads its code, so the write access was never needed.
- A new test runs the door's own rule (`host_reach()`) on recall's compose file, so the door would allow exec into recall.

## Files changed

- `services/orion-recall/docker-compose.yml`: `:ro` on the code bind, with a comment.
- `services/orion-recall/tests/test_compose_code_mount_read_only.py`: new test.
- `.github/workflows/lived-memory-recall-tests.yml`: runs the new test; recall's compose file, the test and the door's `door.py` now trigger the workflow.
- `docs/superpowers/pr-reports/2026-12-02-recall-code-mount-read-only-pr.md`: this report.

## Schema / bus / API changes

None.

## Env/config changes

None. No env keys changed.

## Tests run

```text
pytest tests/test_compose_code_mount_read_only.py  -> 14 passed, 1 skipped (live check, deploy step only)
Same test with :ro removed  -> 4 failed (one per repo root): host_reach says writable:<root>/services/orion-recall/app
docker compose ... config  -> exit 0; bind renders as read_only: true
```

The door's own rule, run on recall's live `docker inspect`:

```text
live (rw):  writable:/mnt/scripts/Orion-Sapienform/services/orion-recall/app
after :ro:  None   (no reason to refuse; exec passes)
```

## Evals

No eval harness covers this. The live check is the deploy proof below (a refusal row before, an allow row after). It does not wait for a canary window: none is set in `.env_example` (`ORION_DOCKER_DOOR_CANARY_WINDOWS=` is empty).

## Docker/build/smoke checks

Compose config validated. Not deployed: deploying needs Juniper's OK.

Recall writes nothing under `/app/app`. The only files opened there are reads (`app/profiles.py`, `app/recall_eval.py`). Python skips writing `__pycache__` on a read-only mount without failing.

## Deploy (after merge, with Juniper's OK)

`scripts/safe_docker_build.sh orion-recall up -d --no-build` from clean synced main. Then:

1. `docker inspect orion-athena-recall --format '{{json .Mounts}}'` shows `"RW":false`, and `/health` answers.
   The door's own rule on the live container: `cd services/orion-recall && ORION_DOOR_LIVE_CHECK=1 PYTHONPATH=. python3 -m pytest -q tests/test_compose_code_mount_read_only.py -k live` passes.
2. Control, captured before deploy (2026-12-02 09:42:49Z): the same exec was refused, `"reason": "writable:/mnt/scripts/Orion-Sapienform/services/orion-recall/app"`.
3. Live proof without waiting for a canary window: one exec through the door, from its only allowed caller:
   `docker exec orion-athena-harness-governor docker -H tcp://orion-athena-docker-door:2375 exec orion-athena-recall ls /app/app`
   It should pass, and the door's record (`/mnt/storage-warm/orion-record/docker-<date>.jsonl` on the host) should show `"decision": "allow"`.

What runs: the bind mirrors the host's primary checkout, so recall runs whatever that checkout holds when the container starts. `:ro` changes who can edit that code from inside the container. It does not change which code is live. A look inside recall shows the host tree's state.

Old `__pycache__` files in `services/orion-recall/app/` (gitignored) stay. After `:ro`, Python can't refresh them. It checks each source file's timestamp, ignores any stale bytecode, and compiles in memory at start. No cleanup needed.

## Review findings fixed

- Finding: "Fixes #4149" would auto-close a needs-juniper issue before the live proof.
  - Fix: "Refs #4149" in the report and the commit message; decision recorded on the issue.
- Finding: the test skipped relative, `~` and long-form binds (false pass), and failed on `:z,ro` (false fail).
  - Fix: parse the mode list and the long form; added `test_mode_parsing`.
  - Evidence: 3 passed; with `:ro` removed, the bind test fails.
- Finding: the report named only one read in `/app/app`. Fix: it now names both.
- Orion r1 Q2: the test covered every host bind, but the door only cares about code binds.
  - Fix: the test is scoped to code binds (source under the repo root, `/mnt/scripts`, `.` or `~`).
- Orion r1 Q1/Q3: added a live exec proof through the door, plus a plain note on which code runs and on `__pycache__`.
- Orion r2 Q2: the test copied the door's rule, and wrongly (the door also refuses writable binds under /home, /var and others).
  - Fix: the test now loads `services/orion-docker-door/app/door.py` and runs `host_reach()` on recall's compose mounts and host settings.
  - Evidence: 4 passed; with `:ro` removed, `host_reach` returns `writable:...` and the test fails.
- Orion r2 Q5: captured a refusal row for the same exec before deploy (control).
- Orion r3 Q1: the report said #4149 closes on a canary window; the reply said it closes on the deploy rows. No canary window is configured.
  - Fix: the deploy rows are the proof. Report text changed; noted on #4149.
- Orion r3 Q2: the test could pass by accident. A `${VAR}` with no default became an empty source, and `host_reach` skips an empty source.
  - Fix: an unset variable with no default now fails the test. Every volume must produce a mount or be a named volume. The test runs with four repo roots, not only the compose default. A live check (`ORION_DOOR_LIVE_CHECK=1`) runs `host_reach` on the running container's `docker inspect`.
  - Evidence: 14 passed, 1 skipped; with `:ro` removed, 4 failed.
- Review (subagent) on the r3 commit: a long-form bind's `${VAR}` source was never resolved, so a writable long-form bind passed; and the test left out four host settings the door checks (`userns_mode`, `uts`, `cgroup`, `device_cgroup_rules`).
  - Fix: long-form sources resolve; the four settings are modelled; `volumes_from` fails the test; `${VAR-x}` and `${VAR:?x}` fail with a plain error; parsing tests no longer read the runner's environment.
  - Evidence: a regression test for each; 14 passed, 1 skipped.
- Orion r3 Q3: no CI job ran the test. Fix: added to `lived-memory-recall-tests.yml`, with compose, test and `door.py` in its trigger paths.

## Risks / concerns

- Low: a future dev habit of editing code live inside the container stops working. The bind still mirrors the host checkout, so host edits still show up.
- Not fixed here, needs Juniper: an allowed exec can reach the Postgres superuser (#4201). Recall holds a superuser DSN; sql-db, already open to exec, has local trust auth. So this PR adds no new power, but Juniper should decide before deploy.
- Not fixed here: vision organs have the same writable code binds (#4200).
- Issues opened: #4188, #4200, #4201. Refs #4149. Juniper's decision (2026-12-02): recall read-only; Hub stays blocked (host network). It is recorded on #4149. Close #4149 on the deploy proof: the control refusal row (09:42:49Z) and one `allow` row for the same exec after deploy. Hub's refusal stays on purpose.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
