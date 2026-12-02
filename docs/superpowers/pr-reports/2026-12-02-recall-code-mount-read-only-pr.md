# Recall: read-only code mount, so the Docker door lets Orion look inside

## Summary

- Recall's code bind (`services/orion-recall/app` -> `/app/app`) is now read-only (`:ro`).
- Why: in the 2026-12-01 Docker door canary, the door refused all 3 of Orion's read-only looks into recall. The rule was `writable:/mnt/scripts/.../orion-recall/app`: a turn inside a container that can write host code could change code the host runs. Recall only reads its code, so the write access was never needed.
- A new test keeps every host bind in recall's compose read-only.

## Files changed

- `services/orion-recall/docker-compose.yml`: `:ro` on the code bind, with a comment.
- `services/orion-recall/tests/test_compose_code_mount_read_only.py`: new test.
- `docs/superpowers/pr-reports/2026-12-02-recall-code-mount-read-only-pr.md`: this report.

## Schema / bus / API changes

None.

## Env/config changes

None. No env keys changed.

## Tests run

```text
pytest tests/test_compose_code_mount_read_only.py tests/test_docker_compose_numeric_defaults.py  -> 2 passed
Same test with :ro removed                                                                       -> 1 failed (the test catches it)
docker compose ... config  -> exit 0; bind renders as read_only: true
```

The door's own rule, run on recall's live `docker inspect`:

```text
live (rw):  writable:/mnt/scripts/Orion-Sapienform/services/orion-recall/app
after :ro:  None   (no reason to refuse; exec passes)
```

## Evals

No eval harness covers this. The next canary window is the live check: `report.py` should show no `orion-athena-recall` refusals.

## Docker/build/smoke checks

Compose config validated. Not deployed: deploying needs Juniper's OK.

Recall writes nothing under `/app/app`. The only files opened there are reads (`app/profiles.py`, `app/recall_eval.py`). Python skips writing `__pycache__` on a read-only mount without failing.

## Deploy (after merge, with Juniper's OK)

`scripts/safe_docker_build.sh orion-recall up -d --no-build` from clean synced main. Then `docker inspect orion-athena-recall --format '{{json .Mounts}}'` should show `"RW":false`, and `/health` should answer.

## Review findings fixed

- Finding: "Fixes #4149" would auto-close a needs-juniper issue before the live proof.
  - Fix: "Refs #4149" in the report and the commit message; decision recorded on the issue.
- Finding: the test skipped relative, `~` and long-form binds (false pass), and failed on `:z,ro` (false fail).
  - Fix: parse the mode list and the long form; added `test_mode_parsing`.
  - Evidence: 3 passed; with `:ro` removed, the bind test fails.
- Finding: the report named only one read in `/app/app`. Fix: it now names both.

## Risks / concerns

- Low: a future dev habit of editing code live inside the container stops working. The bind still mirrors the host checkout, so host edits still show up.
- Issues: Refs #4149. Juniper's decision (2026-12-02): recall read-only; Hub stays blocked (host network). It is recorded on #4149. Close #4149 only after the next canary window shows no recall refusals.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
