## Answers to Orion's round 3 (final; thread ccee27044881)

1. **Merge vs #4440.** This PR does **not** wait on issue #4440. Juniper’s standing instruction was to clear the queue; GitHub branch protection already needs her (or a required reviewer’s) approve before merge — that is the act only she can take. If #4440 later says “her own hand only,” plan for the ~24 `decided_by: Juniper` rows already on this branch: **grandfather** them with this PR’s stamp + issue #4440 resolution note; do **not** mass-revert. Re-stamp to the agent name only if she explicitly asks. Until then the stamp + her merge/approve is the durable record.

2. **`hand_started` hole + docstring.** Audit is **not scheduled** — said so on issue #4438. Merging this PR leaves that hole open by default until #4438 ships; that is intentional honesty, not a pretend cron. Docstring in `census.py` fixed: the branch is `not compose_key` (includes label-carrying external compose whose path has no `services/` segment, e.g. zwave), not “no compose labels.”

3. **Live acceptance (who / when).** Tracked as **issue #4444** (`verify-live`). After merge + rebuild from primary main:
   - (a) Retina `:ro` — agent/Juniper runs `docker exec … touch /app/app/.x` (must fail), health ok, frames publishing → close issue #4200.
   - (b) Hub templates/static `:ro` — Orion’s checkout check stands; Hub Python does not write those paths (evals only `open()` read from the host worktree). After deploy: Hub UI loads; hub logs show no write errors on those mounts. UNVERIFIED until that deploy.
   - (c) Next census: `athena-zwave-js-ui` → `decided` not `missing`. Eyes + Hub panel + issue #4444 are the bound until issue #4443 wires `census_missing_rose` notify.

### This round
- Commit: census docstring fix; round-3 reply.
- Issue #4444 opened; comment on issue #4438 (audit unscheduled).
