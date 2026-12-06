# Handoff: safe sandbox and mesh least privilege (2026-12-05)

Start a new session from this file. Spec: `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md` (PR #4360). **The status line at the top of that spec is stale** — it still says A2+A4/D3 are open; they are live (below). Prefer this handoff for “what’s done / what’s next.”

Juniper’s goal for the arc: make Orion safe for **new projects**, then when those patterns are solid, **port them into general primitives**.

Facts checked 2026-12-05 (after PR #4436 merge + live redeploy of vision-retina, hub, door census restart).

## Done (live)

### Swing A — the door is a wall

- **A1+A3** (PR #4411): governor lost the real Docker socket; Hub agent-claude mode removed; sandbox sync / wall cutover. Turns that need Docker go through the door.
- **A2+A4** (PR #4423): turn-step record beside Docker calls; shadow tripwires; door health / fault path. Tripwire **notify rules are still empty** in live compose (`notify_rules=[]`) — shadow only until issue #4443.

### Swing C — Hub shells next to a socket

- Effectively done inside A1: Hub never spawns `claude` (gate test `test_hub_has_no_claude_spawn.py`). Agent-style work runs through the governor.

### Swing D (partial) — least privilege gates

- **D2** (PR #4406): `scripts/check_host_reach.py` + `config/integration/host_reach.yaml` in CI. New host reach without a decided entry fails the gate. Superuser DSN count cannot grow past `superuser_dsn_ceiling` (24).
- **D4** (same PR #4406): cut privileged containers and the `/root` key mount pattern.
- **D3** (PR #4432): hourly live census → record JSONL + bus + `orion_host_reach_census` + Hub Host-reach panel (red on missing/unreviewed/drift; stale if last good run >2h).
- **Clear-queue** (PR #4436, verified live): vision/hub code mounts `:ro`; keepers decided; `hand_started:athena-zwave-js-ui` for external zwave compose; ceiling **22**. Live census after deploy: `reaching≈15`, `drift=0`, `missing=0`, all shown rows `decided`. Closed issue #4200 and issue #4444.

## Waiting on Juniper

- **issue #4440** (`needs-juniper`, design): may agents mark `host_reach.yaml` `decided_by: Juniper` under a standing chat instruction + PR stamp, or must every decide be her own hand? Spec rule 6 still says only she marks decided. PR #4436 stamped authorization on the PR; #4440 asks whether to amend the spec.
- **issue #4402** (`needs-juniper`, verify-live): power-guard shutdown key — confirm `command=` in root `authorized_keys` and rotate/delete the old key. Decided as accepted risk in the registry until then.
- **issue #4201** (and #3680): Postgres superuser still reachable via env DSNs / trust paths until **D1**. Not a decide question — needs the D1 design and ship.

## Still open (next work)

Ordered for the goal “safe new projects → then primitives”:

1. **Swing B — projects are the sandbox**  
   Project folder under `/mnt/orion-fcc/projects/<id>`, `orion_project` row, steps as normal governor turns behind the wall. `dig project open` refuses while the wall is not up (wall is up). This is the capability that makes “new projects” real. Issue #3428 was parked until guardrails existed — **guardrails are now up**.

2. **D1 — per-service Postgres roles** (own design spec, not written yet)  
   Each service writes only its tables; superuser DSN leaves service envs; closes issue #4201 / issue #3680. Largest mesh least-privilege job. Spec said start D1 design in parallel with A — it has not started.

3. **D3 hardening leftovers** (filed; panel is already green for the visible set)
   - issue #4441 — census misses `data:` binds and `/mnt/orion-fcc` writable (`HOST_WRITE_PREFIXES` hole); memory stores can be invisible on the panel.
   - issue #4442 — live `devices` should include host paths (bare `devices` can green-light a later path).
   - issue #4443 — enable `census_missing_rose` / tripwire notify so cut-before-rebuild windows page someone.
   - issue #4438 — `hand_started:` orphan audit (not scheduled; hole by default until this lands).
   - issue #4437 — biometrics still mounts Postgres/graph data dirs (accepted risk).
   - issue #4439 — office/closet env `CHANGE-ME` serial paths; containers not running.

4. **Registry backlog** — **22 unreviewed** entries under the ceiling (lanes, voip, analytics, office-env templates, etc.). Not on the live red panel after clear-queue. Cut or decide as follow-ups; do not reopen a permission loop for every row.

5. **Watched, out of this arc’s current patch** — issue #4359 (per-channel publish limits / acts over the bus).

## Live proof (do not re-derive from config alone)

```bash
# mounts
docker inspect orion-vision-retina orion-athena-hub \
  --format '{{.Name}} {{range .Mounts}}{{if or (eq .Destination "/app/app") (eq .Destination "/app/orion") (eq .Destination "/app/templates") (eq .Destination "/app/static")}}{{.Destination}} rw={{.RW}} {{end}}{{end}}'

# latest census
docker exec orion-athena-sql-db psql -U postgres -d conjourney -c "
WITH latest AS (SELECT run_id FROM orion_host_reach_census ORDER BY run_at DESC LIMIT 1)
SELECT registry_status, count(*) FROM orion_host_reach_census
WHERE run_id = (SELECT run_id FROM latest) GROUP BY 1 ORDER BY 1;"

cat /mnt/storage-warm/orion-record/.census_status.json
```

After PR #4436 deploy (2026-12-05 ~08:50Z): all four retina + hub code/template binds `rw=false`; census `drift=0`, `missing=0`, zwave `decided`.

## Recommended next patch

**Swing B (projects sandbox) design → thin first implementation**, with **D1 design** started in parallel (proposal mode: capability, data, privacy, trace, failure mode, rollback).

Do not treat “Hub Host reach is green” as arc-complete. Do not expand D3 leftovers into a cathedral before B/D1 unless a leftover is blocking a project or a live hole (prefer #4441 if memory binds stay invisible).

## Checks for the next session

- Spec status line still wrong — update it when the next sandbox PR touches the doc (A1+A3+A2+A4+D2+D3+D4 live; B and D1 open).
- After any host-reach cut that deletes registry rows before compose rebuild: rebuild immediately; #4443 still silent.
- `graphify query` / this handoff before re-grepping the whole swing map.
- Work in a worktree (`scripts/new_worktree.sh`); deploy only from primary `main` via `scripts/safe_docker_build.sh`.
