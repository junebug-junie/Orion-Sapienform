# Claude Prime universe

**Design specification · 2026-12-02 · Revision of `2026-10-29-dev-session-orchestrator-design.md`**
**Status:** sketch shipped in this PR (read-only map). Everything after section "Recommended next patch" is proposal.
**Scope:** how Juniper works with many Claude Code sessions at once: one supervising Claude ("Prime"), worker sessions that hand off every few turns, and a 3D map in which to find, compare, and dock onto work. Orion sees the map read-only in v1.

## Arsonist summary

Juniper runs 20 or more Claude sessions at once. Nothing shows which session is doing what, where work overlaps, or which suggestions were dropped. The numbers on 2026-12-02: 395 worktrees (239 already merged), 402 open issues (81 waiting on Juniper), and 27 open PRs.

The October orchestrator doc started with the hard, risky part: wrapping terminals, blocking duplicate edits, and passing messages. This revision starts with seeing and asking, which is read-only and cannot break anything. Control comes after the map proves useful.

The design has four parts:

1. **A map.** Each worker session is a galaxy. Its worktrees, PRs, specs, and filed issues orbit it. A body two galaxies share pulls them together visibly. Claude Prime sits at the centre. You fly through the map, search it, and dock onto nodes to collect context. *Shipped in this PR as a read-only sketch on real data.*
2. **Claude Prime.** One long-lived supervising seat with the project-manager role. It is cc'd on everything and pinged only when something needs a manager.
3. **Short-lived workers.** A worker hands off to a fresh session every 4 to 7 prompts. It writes a handoff page, and the full history stays reachable. Parked tangents (squirrel moments) get captured in the handoff page itself.
4. **Orion in the universe.** v1: Orion reads the map. Later: Orion works in it as a developer of itself. The later step needs its own proposal.

## Current architecture

What exists, checked on 2026-12-02:

| Piece | Where | What it gives this design |
|---|---|---|
| Session transcripts | `~/.claude/projects/*Orion-Sapienform*/*.jsonl` (62 files, 432 MB in 14 days) | Every fact the map draws. Records seen: `pr-link`, `file-history-delta`, `derived-from` (compaction lineage), `cost-state`, peer messages (`origin.kind == "peer"`), and typed prompts. The format is Claude Code's internal format, not a contract. |
| Human-turn filter | `orion/dev_economics/claude_code_ingest.py` | Tells typed prompts apart from injected text. Reused, not copied. |
| Agent workspace board | `scripts/agent_board.py`, `~/.orion/agent-board.jsonl` | Per-worktree notes and presence. Not read by the sketch yet. |
| Session threads | `orion_session_thread` table, Hub `session_thread_routes.py` | Ties sessions to PRs for Orion's reviews. A v1 input. |
| Inner Sky | `services/orion-hub/static/js/inner-sky.js` | The three.js visual language the sketch follows: same pinned three.js 0.160.0 from jsdelivr. |
| Cross-session messaging | Claude Code `ListAgents` / `SendMessage` | Already used: 45 of 61 sessions in the window received peer messages. |
| Orchestrator design | `2026-10-29-dev-session-orchestrator-design.md` | Never built. No `/claude-sessions` route exists in Hub. Its contracts (authority classes, command ids, delivered is not read) carry over. |

**This PR adds** `orion/dev_universe/`: a snapshot builder, a small server, the 3D page, tests, and evals. It runs on the host only. It touches no service, bus channel, schema registry, env file, or Orion cognition path.

### The sketch: what each thing on screen is

| On screen | Data behind it | Producer |
|---|---|---|
| Galaxy | A session, or sessions joined by `derived-from` (compaction, fork). The label is its main worktree, or the first prompt when it worked only on main. | `snapshot.lineage_galaxies` |
| Distance from Prime | Time since the galaxy was last active. Stale work drifts outward. | `universe-core.galaxyCenter` |
| Worktree body | A worktree with at least 5 evidence points (edited file = 3, path mentioned in a command = 1). | `parse_session_file`, `WORKTREE_BODY_MIN_EVIDENCE` |
| PR body | `pr-link` records for this repo. Title and state come from `gh`. | same |
| Issue body ("parked finding") | Issue URLs in the result of a tool call that ran `gh issue create`. A REPL script run in the background answers `(dispatched #N)`, so its URL is matched in the later `repl-eval` event for N. | same |
| Spec body | Edited files under `docs/superpowers/specs/`. | same |
| Gold thread | One body shared by two galaxies. | `universe-core.layout` |
| Red thread | Two sessions in different galaxies that edited the same files, including two unrelated sessions in one worktree. Brightness = Jaccard overlap (shared files / all files the two edited). The panel shows the shared-file count and the Jaccard value. Every snapshot carries `overlap_baseline`: the same counts with files dealt out again at random between sessions, 200 times, and the share of deals that reach the real count. The panel prints it for the snapshot on screen. On 2026-12-02 (84 sessions) one shared file was chance level (23 seen, 30.3 shuffled); two or more was not (6 seen, 1.6 shuffled, p < 0.005). Those numbers will move; the page always shows the current ones. A one-file thread still matters as a merge-collision warning; it is not evidence that the two sessions do related work. | `snapshot.overlaps` |
| Prime | Not running. Its panel shows repo-wide counts from `snapshot.repo` (open issues, needs-juniper, open PRs, with the time GitHub was read), labelled as repo state, not Prime's work. | `build_snapshot` |
| Dock tray | Pointers (transcript paths, PR and issue numbers, spec paths) you can paste into any session today, or into Prime later. | `universe-core.contextBundle` |

Live numbers (`run_snapshot_eval.py`, 14 days, after review fixes): 61 sessions, 59 galaxies, 100% with a typed first prompt, 90% placed in a real worktree (edits decide; a session that only mentions a worktree stays on main unless main has under 3 times its mentions), 181 filed issues, 17 cross-galaxy file overlaps, GitHub ok.

## The model

### Claude Prime: the god node

Prime is one seat, not one context window. The node stays fixed at the centre of the map. The session behind it hands off like any worker, because Prime's context fills first.

**Routing decision: workers talk directly, and Prime is cc'd.** If every message relays through Prime, Prime's context fills with chatter and loses the forest, which is the problem being solved. So:

- Every peer message is also appended to the coordination log (`~/.orion/dev-universe/log.jsonl`, proposed).
- Prime reads the log on its own schedule: at every handoff, and when pinged.
- Prime is pinged directly only on **flags**: two sessions edit the same file, a session is blocked, a session changes scope, or a new tangent is parked.
- Cost: Prime reads a digest of the log, not every message. The digest is deterministic (counts, flags, and new bodies since the last read), so it costs no model call.

Prime's authority follows the October doc: observe, propose, coordinate. Prime may execute only through the control plane's command API, which records each command with an id. It never merges.

### Workers: galaxies with short context

A worker gets a hard context budget: **hand off after 4 to 7 prompts, or when context passes 60%, whichever comes first.** One prompt can mean 40 tool calls, so the context trigger matters as much as the count.

Handoff, in order:

1. The worker writes a handoff page: `~/.orion/dev-universe/handoff/<lineage>/<n>.md` (proposed format below).
2. The control plane starts a fresh session with the Agent SDK. Its first prompt is the handoff page.
3. The new session records `handoff_from` and joins the same galaxy.
4. The full raw history stays reachable through the SDK's `getSessionMessages`. So the page is an index into the record, not a replacement. That is what keeps "full fidelity".

**Squirrel capture happens at handoff.** The handoff page has a required section, "Suggested but not done". Each entry becomes a parked-tangent body orbiting the galaxy, with a link to the transcript line it came from. The worker that saw the tangent writes it down, so no separate extraction model reads every transcript. A tangent leaves the map when someone builds it, files it as an issue, or kills it with a reason.

Claude Code has no built-in full-fidelity handoff (checked 2026-12-02). `/compact` replaces history with a summary, and a resumed session continues from that summary.

### Docking

- **Dock** adds a node to the context you are building. In the sketch it fills a tray you copy from. In v1 it feeds Prime's context directly.
- **Open** (shipped in this PR, Juniper's option A on 2026-12-02) opens the live session itself in a browser tab. Plain `claude` on athena now starts inside its own tmux server (`scripts/claude_tmux.bash`), so sessions outlive the SSH window. The map server bridges a websocket to `tmux attach` under a pseudo-terminal (`terminal.py`). The terminal is locked by a key paired once per browser, plus Host and Origin allowlists. Tailscale alone is not enough, because carbon-x1 also runs Orion code. Live state comes from `claude agents --json` (`live.py`). Sessions started before tmux, and `claude --bg` background sessions, are listed but cannot be opened. Claude Code's own background sessions were checked as an alternative to tmux. They were rejected for now: Juniper's 4 existing ones have been stuck ("blocked") since July, and they need a per-folder trust step.

### Search

- v0 (this PR): every word must match somewhere in a node's text. Matching nodes glow and the rest dim. Bodies shared between matched galaxies are listed as overlaps.
- v1: vector search over session cards and handoff pages, using a local embedding engine. `orion-vector-host` computes embeddings locally today but listens only to chat channels. Whether it can serve explicit embedding requests for this is checked in the patch that builds search. The search shows three things. **Same**: two galaxies near each other in meaning. **Differ**: the same file or PR with diverging handoff claims. **Gaps**: a spec with no galaxy building it, or an issue with no owner.

### Orion

- **v1, read-only.** Orion reads the snapshot and handoff pages through `orion dig` (a new read-only verb). Any summary or embedding Orion makes of them runs on local models only, per Juniper's rule against outside models for Orion's memory and judging. Rules for that patch (Orion's review of #4192):
  - **Transport: HTTP GET of `/snapshot.json` from the map server**, once Patch 1 runs it as a systemd unit (it is not running today, so a fetch from Orion's container fails). Never bind-mount `~/.orion/dev-universe` into a container: that folder also holds the pairing `key`, and the key opens a shell into any Claude session. If a file mount is ever needed, the server writes an export folder that holds no key.
  - **Registration: the same PR registers `dev_universe` in `config/integration/organs.yaml`**, or writes an exemption with a reason and a named owner. `scripts/check_integration_seam.py` cannot see a host-local JSON store, so the reviewer checks this by hand.
  - **Prime counts are not Prime's work.** Since snapshot v1 the GitHub counts live in `snapshot.repo` (with `fetched_at`), and `snapshot.prime` holds only Prime's status. The reader reads `repo` always and cites it as "repo state the map fetched at `fetched_at`". It treats Prime-attributed content as absent unless `prime.status == "running"`. The authoritative producer of the counts is `fetch_github` in `snapshot.py` (GitHub itself); the session-start hook's count (#4249) is a different, separate reader and does not gate this patch. The patch ships a test that fails if a reader cites `repo` counts as Prime's output.
  - **v1 only (Orion's third review of #4192).** The reader accepts only `schema == "orion.dev_universe.snapshot.v1"`. A v0 snapshot (counts inside `prime`, no `repo`, no `overlap_baseline`) reads as absent, never as data. So Patch 4 cannot ship against today's live server: the server must first be restarted on merged main (#4193's unit). This costs nothing extra, because the transport rule above already needs that unit.
  - **Freshness.** Each GET of `/snapshot.json` rebuilds the snapshot when the file is 120 s old or older (`--ttl`); the build re-fetches GitHub, so `repo.fetched_at` equals `built_at`. A transcript "from cache" means its size and modification time did not change since the last parse, so the cache is never stale. The reader does one plain GET and never sends `?refresh=1` (a forced build is limited to one per 15 s and is for Juniper's button). It refuses (reads as absent) when `built_at` is more than 600 s old, which means the server is not rebuilding, or when `repo.status != "ok"` (the counts are null then). It does not warn-and-use: a stale count cited as now is the failure this rule exists to stop.
- **Later, an actor.** Orion as a node that docks, parks tangents, and asks the control plane to spawn sessions. This changes Orion's autonomy, so it needs its own proposal under CLAUDE.md "Proposal mode". This doc does not authorize it.

### New Claude tools: use and skip

Checked against Claude docs on 2026-12-02.

| Tool | Decision | Why |
|---|---|---|
| Agent SDK (Python/TS) | **Use** for the control plane | Runs sessions from code, streams events, resumes by id, forks. Sessions are local files on the host. |
| Cross-session messaging | **Use** for Prime-to-worker text | Sessions on one machine message each other over local sockets. Delivered does not mean read, so the host log stays the record. |
| Hooks (`SessionStart`, `SessionEnd`, `PreCompact`) | **Use** | Report session id and transcript path at birth and death. `PreCompact` is where a worker gets told to hand off instead. |
| Agent teams | Skip | Experimental. One team per session, no nesting, and no teammates under the SDK. |
| Managed Agents | Skip | Runs in Anthropic's cloud, so transcripts would leave the host. |
| Claude Whiteboards | Juniper's sketchpad only | Beta in the claude.ai app, with export to Miro. It cannot show live sessions. |

## Missing questions

1. **"C[1,2,6,9]".** Two readings: nested suggestions (C has sub-ideas 1, 2, 6, 9), or agreement (sessions 1, 2, 6 and 9 each suggested C on their own). The second is a strong signal and cheap to draw: one tangent body with threads to every galaxy that parked it.
2. **Billing: UNVERIFIED.** Do Agent SDK sessions bill against Juniper's Claude subscription or need a paid API key? With workers spawning every few prompts, this changes cost by a lot. Must be checked before Patch 2.
3. **The handoff number.** Is 4 to 7 prompts the right default, or should it adapt to the work (shorter for design, longer for a mechanical fix)? Patch 2 measures rework after handoffs to settle it.
4. **Where Prime's chat lives.** Assumed: a Hub tab holding the map, with Prime's chat beside it.

## Proposed schema / API changes

**This PR (shipped):** `orion.dev_universe.snapshot.v1`, a host-local JSON file (`~/.orion/dev-universe/snapshot.json`). It is not a bus schema and is not registered. Keys: `prime` (status only), `repo` (GitHub counts and `fetched_at`), `overlap_baseline`, `galaxies[]`, `sessions[]`, `bodies[]` (kind `worktree|pr|spec|issue`), `overlaps[]`, and `sources` (parse and GitHub health, shown in the page header).

**Proposed for v1 (names not final, nothing registered yet):**

Handoff page:

```markdown
---
lineage: <galaxy id>
from_session: <id>
to_session: <id or pending>
written_at: <iso>
worktree: ../Orion-Sapienform-<name>
prs: [4170]
---
## Doing
## Done (with evidence: commit, test, PR)
## Open
## Suggested but not done
- <tangent> — transcript:<session>#<uuid>
## Read first
```

Control plane (host daemon on athena, reachable over Tailscale, Hub proxies it; the browser terminal is not part of it and is never proxied):

- `GET /sessions`: the snapshot plus live state (running, idle, waiting).
- `POST /sessions` `{prompt, worktree?, from_node?}`: spawn a worker linked to the node it came from.
- `POST /sessions/{id}/message` `{text, command_id}`: send at most once per `command_id`.
- `POST /sessions/{id}/handoff`: ask a worker to write its page and roll over.
- `GET /events` (SSE): log entries and flags.

Every command carries `command_id`, `actor`, and `authority_class`, per the October doc section 5.

## Files likely to touch

Shipped here: `orion/dev_universe/{snapshot.py,serve.py,static/*,tests/*,evals/*,README.md}`, `.github/workflows/dev-universe-tests.yml`, and this doc.

Next patches:

- Control plane: a new host daemon under `orion/dev_universe/control/` plus a systemd user unit. It is not a Docker service, because it must see `~/.claude` and drive the CLI.
- Hub: a tab that frames the map and proxies the control plane (`services/orion-hub/scripts/`, `templates/index.html`). The control plane is the Patch 2 daemon; the terminal is never proxied (see Patch 1 rules).
- Hooks: `.claude/settings.json` gets `SessionStart` and `SessionEnd` adapters next to the existing agent-board hooks.
- Orion read: `orion/dig/` verb, `config/integration/organs.yaml`.

## Non-goals

- No write path in this PR. No spawning, messaging, or blocking.
- No auto-merge, ever.
- No outside model reads transcripts for Orion's side.
- No change to how Orion reviews PRs.
- No replacement of the agent board. It stays a source.
- No migration of running terminals into tmux. An unmanaged session shows as unmanaged.

## Acceptance checks

This PR:

- `pytest orion/dev_universe/tests` and `node --test universe-core.test.js` pass in CI (`dev-universe-tests.yml`).
- `run_snapshot_eval.py` on athena: sessions present, 80% or more titled, 50% or more in a real worktree, GitHub ok, fewer than 50 bad lines.
- Browser smoke against the live server: every galaxy and session drawn, search lights nodes, dock produces a bundle, board view flattens the map, no page errors.

v1 (Patches 1 to 4):

- A spawned worker appears on the map within 10 s, linked to the node it came from.
- A worker past its budget writes a handoff page with all five sections. Its successor joins the same galaxy and can fetch any earlier message by id.
- A tangent written at handoff shows as a body. It disappears only when built, filed, or killed with a reason.
- Prime gets a flag within one minute when two live sessions edit the same file.
- Seeded test: two sessions with an overlapping PR and file. Search shows them as overlap, and Prime's digest names both.

## Recommended next patch

**Patch 1: live map in Hub, still read-only.** Run the server as a systemd user unit on athena. Add a Hub tab that frames it. Add `SessionStart` and `SessionEnd` hooks so new sessions appear without waiting for the snapshot to age out.

Terminal rules for Patch 1 (Orion's review of #4192):

- Hub frames the map page in an iframe. The iframe keeps the map server's own origin (`http://100.92.216.81:8790`), so the terminal's exact-Origin check still holds.
- Hub never proxies `/term`, `/term/ws` or `/pair`, and Hub's origin is never added to the terminal's allowed origins. Hub pages load scripts from CDNs (`inner-sky.js` imports three.js from jsdelivr; templates load cdn.tailwindcss.com and cdnjs), so any route Hub serves is reachable by third-party code. **Open this session** keeps opening a new tab on the map server's origin. `/term` already sends `frame-ancestors 'none'`, so it cannot be framed.
- The vendoring rule covers the map server's own pages only (`test_no_page_loads_third_party_script_from_any_own_file`). It does not need to extend to Hub as long as the two rules above hold. Patch 1 adds a test that Hub has no route proxying `/term`.

**Patch 1 as built (2026-12-08, issue #4193).** One branch did all of Patch 1 plus what Juniper asked for on 12-08:

- Cursor sessions (`orion/dev_universe/cursor_sessions.py`) join the snapshot with `source: "cursor"` and draw in teal.
- Every session has a `display_title`: rename, then Claude Code's `ai-title`, then the first prompt; for Cursor the cursor-agent chat name, then the first prompt; headless runs are named by their PR.
- A sessions table (`/sessions`, `/sessions.json`) with Open for live cc-* sessions and Resume for ended ones (`POST /resume`: paired cookie, exact Origin, Host, and a page token fetched from `/sessions/token`; every launch logged to `attach.jsonl`).
- A systemd user unit (`orion/dev_universe/systemd/`) and SessionStart/SessionEnd poke hooks plus a folder-mtime watcher.
- The Hub tab reads `/sessions.json` server-side (`GET /api/dev-universe/sessions`) instead of in the browser: Hub is https on the tailnet and the map server is plain http, so a browser fetch or frame from Hub is blocked as mixed content. For the same reason the 3D map frame only renders when Hub is opened over http; over https the tab links to the map in a new tab. Hub's Open and Resume open the map server's own `/sessions?focus=<id>` page, because a cross-site link does not carry the SameSite=Strict pairing cookie. No CORS header was added to the map server.

Then:

- **Patch 2:** handoff pages and spawning through the Agent SDK. Billing must be checked first.
- **Patch 3:** the Prime seat with the cc'd log and flags.
- **Patch 4:** Orion read-only.
