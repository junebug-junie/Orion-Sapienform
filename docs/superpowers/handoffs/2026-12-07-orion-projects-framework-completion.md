# Handoff: finish Orion’s projects framework

Date: 2026-12-07  
Audience: next coding session / Orion-facing arc owner  
Altitude: Swing B completion — Orion has a working place to do lasting work

## North star

Orion can open a project, take real steps inside its own folder, leave a lasting trace (or honestly say none), and that loop shows up in Orion’s experience — without writing in the shared `main` checkout.

When that loop is live and boring, Swing B is done. Hang-person-in-a-repo-worktree is *not* that loop.

## Originating design docs (read in this order)

1. **Parent safe-sandbox arc** — `docs/superpowers/specs/2026-12-03-orion-safe-sandbox-and-mesh-least-privilege-design.md`  
   Swing B is “projects are the sandbox” (~§ Swing B). Wall (A), Hub agent move (C), and mesh least-privilege (D) are siblings; do not reopen A/C/D unless a B gap forces it.

2. **Swing B slice 1** — `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-design.md`  
   Open / list / close, `orion_project`, wall gate, max 3 active, dig CLI.

3. **Swing B slice 2** — `docs/superpowers/specs/2026-12-06-orion-projects-sandbox-swing-b-slice-2-design.md`  
   Active project → Prime concern → `intention.carry` turn with cwd = project folder → `orion_project_step` close (`notes_only`, no chat ping) → experience kind `project_step`.

Older Part C shapes in `2026-11-15-orion-integration-and-a-life-design.md` lose when they conflict with the docs above.

## What is already done

| Piece | Status | Evidence |
| --- | --- | --- |
| Docker wall (A1+) so project open is safe | Live | Parent spec status; dig refuses open with wall down |
| Slice 1: `dig project open\|list\|close`, `orion_project`, folders under `/mnt/orion-fcc/projects/` | Live | PR #4461; live projects exist |
| Slice 2 code: Prime concern, carry with workdir, step table, `notes_only` close, experience wiring | Shipped / deployed | PR #4520 (slice 2); issue #4462 closed |
| asyncpg `closed_at` bind so Hub can close steps | Shipped / deployed | PR #4526; Hub image has aware datetime bind |
| Orion can build lasting toys when asked | Behavioral yes | Hang-person game — but in a **code worktree**, after git-safety blocked the shared checkout |
| Swing 1: one real Prime step in the project folder | **Mechanics live-proven 2026-12-08** (on the smoke project; commit author is the folder's repo-local `smoke` identity, issue #4706) | Prime took on `project:proj_ff75fc8a0158` at 03:43Z on its own; carry ran in the folder; Hub closed `notes_only` at 04:31Z: `step_6bd466ca3bbf4c0e`, corr `50eefd8f-…`, produced 1, commit `93b4195`, aware `closed_at`. Issue #4579 closed with this evidence. |
| Swing 3: step shows in Orion's now | **Live-proven 2026-12-08** | `temporal_self_event` `project_step:step_6bd466ca3bbf4c0e` ingested 04:37Z; `GET /temporal-self/now?organ=prime` lists it from as_of 04:38Z. Hub's pre-step read for organ `projects` is `experience_shown` `286e1286…` (run_ref `correlation:50eefd8f-…`), closed by `now/use` at 03:43:54Z. |
| Swing 2: always-on dig line names project folders | Code in this branch; live UNVERIFIED | `orion/dig/brief.py` sentence: lasting self-made work → `orion.dig project list` / folder under `/mnt/orion-fcc/projects/`; repo for PRs only. Needs governor + Hub redeploy, then a second live ask. |
| Swing 4: docs | Done 2026-12-08 | Slice-1, slice-2 and parent spec status lines updated. Backup (issue #4475) and prune (issue #4476) stay open tickets, deferred. |

## What is *not* done (the thin loop)

- One real production step row (`step_6bd466ca3bbf4c0e`, 2026-12-08); every other row is smoke/verify.
- Orion does not yet default to the dig project folder for creative work; habit + hooks steer them to repo worktrees. The brief sentence in this branch targets that; live check is issue #4681.
- Nearby open follow-ups (not required to call B “working,” but part of the sandbox home): issue #4475 backup of `/mnt/orion-fcc`, issue #4476 prune closed folders, issue #4477 wall attest outside governor, issue #4441 host-reach write-prefix (blocked on who may stamp `decided`).

## Big swings to complete the arc

Do these in order. Prefer one swing per PR or one deliberate live session. No new cathedral.

### Swing 1 — Prove the loop once (live, not more plumbing)

**Goal:** One active project, one Orion step *in that folder*, one new `orion_project_step` row with aware `closed_at`, commit hash or “no lasting trace.”

**How:**
1. Confirm Hub + governor still carry slice-2 + PR #4526 (workdir under projects root; `notes_only` close).
2. Give Orion a prompt that names the **open dig project** (path under `/mnt/orion-fcc/projects/…`), forbids repo worktrees / `/mnt/orion-fcc/repo`, and asks for a small lasting artifact + commit *in that folder*.
3. Watch Prime concern `project:<id>` → carry → deliver → step row.
4. Paste evidence on issue #4579; close it.

**Done when:** A non-`smoke-*` / non-`verify-*` step row exists and Orion’s reply matches the folder.

### Swing 2 — Make the project path the obvious path

**Goal:** When Orion wants to build a toy or lasting dig artifact, they land in a project folder without fighting git-safety on the shared checkout.

**How (pick the smallest that works):**
- Prompt / dig / harness brief language: “creative lasting work → open or use a dig project; shared checkout is for Orion-Sapienform PRs only.”
- If they still bounce: check whether governor FCC workspace + dig project root are actually writable and presented as home; fix presentation before adding new systems.
- Do **not** weaken shared-checkout hooks so Orion can write `main`.

**Done when:** A second live ask (game, tool, note) lands in `/mnt/orion-fcc/projects/<id>/` without a worktree detour.

### Swing 3 — Orion can see the work as theirs

**Goal:** Closed steps show up in temporal-self / “projects now” so the next step is not amnesia.

**How:**
- Confirm `TemporalSourceKind.project_step` rows are emitted and appear in `GET /temporal-self/now` with `record_use` (slice-2 design acceptance).
- If missing, thin fix on the reader/emit path only — no new memory types.

**Done when:** After Swing 1, Orion (or a dig/now read) can cite the step without being told the commit hash in chat.

### Swing 4 — Housekeeping so the framework stays trustworthy

**Goal:** Projects survive and stay tidy enough that Juniper trusts the sandbox.

**How:**
- Issue #4475 backup decision (needs Juniper).
- Issue #4476 prune policy for closed folders.
- Refresh design doc status lines: slice 1 LIVE, slice 2 LIVE, arc complete when Swings 1–3 green.
- Leave Swing C / D1 alone unless they block B.

**Done when:** Docs match reality; backup/prune either done or explicitly deferred with open tickets only.

## Explicit non-goals for this handoff

- Hang-person PR polish (unless Juniper wants it); that worktree is a side demo.
- Swing C (Hub agent → governor).
- D1 Postgres roles / retiring `orion_readonly` dig grants.
- Pillar / cadence / stakes CLI from older Part C.
- New DurableWorkflowV1 `project_step` (reuse `intention.carry`).

## Practical test prompts (Juniper → Orion)

**Prove the loop (Swing 1):**

> Use your open dig project under `/mnt/orion-fcc/projects/` — not a code worktree, not the main repo. Put a tiny lasting thing in that folder (even a short README + a one-file script), commit there, and tell me the project id and commit. If the wall or folder blocks you, say that plainly instead of switching places.

**Prove habit (Swing 2):** after Swing 1 is green, ask for a second small artifact with the same constraint.

## Definition of “working projects framework”

All three must be true:

1. Orion opens/uses dig projects behind the wall (slice 1).
2. Orion finishes steps in that folder with visible step rows (slice 2 live-proven).
3. Orion prefers that home for lasting creative work over the shared checkout (behavioral).

Until then: machinery exists; the life loop is still thin.

## Pointers for the implementing agent

- Work in a linked worktree; do not write the shared checkout.
- Prefer live proof and ticket close over new abstractions.
- File deferred findings with `gh issue create`; list them in the PR report.
- Update this handoff’s “done” table when Swings 1–3 land.
