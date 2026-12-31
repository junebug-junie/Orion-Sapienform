# Claude Prime universe

**Design specification · 2026-12-02 · Revision of `2026-10-29-dev-session-orchestrator-design.md`**
**Status:** Patch 1 shipped (PR #4685). Patch 2 + 3 designed in the section "Patch 2 + 3" (2026-12-09) and built in the same PR.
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

A worker gets a hard context budget: **hand off after 4 to 7 prompts, or when context passes 60%, whichever comes first.** One prompt can mean 40 tool calls, so the context trigger matters as much as the count. (The 60% rule is superseded by issue #5229: the limit is now a token count, 250,000 since 2026-12-22.)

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
| Hooks (`SessionStart`, `SessionEnd`, `PreCompact`) | **Use** | Report session id and transcript path at birth and death. `PreCompact` cannot add text to the session, so a worker is told after a tool call instead (issue #5229). It can block: tested once on 2026-12-16, an automatic compaction was skipped, the next request went through with the full context, and compaction came back on the next step. |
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

- **Patch 2 + 3:** one PR, designed in the next section. No Agent SDK.
- **Patch 4:** Orion read-only.

## Patch 2 + 3: workers, handoff, tangents, and the Prime seat (design, 2026-12-09)

Juniper asked on 2026-12-09 for Patch 2 and Patch 3 as one PR. This section is the design for that PR. Where it disagrees with the older text above, this section wins.

### Arsonist summary

Sessions run long, fill their context, and drop the ideas they had along the way. This PR makes a session hand off to a fresh one before that happens. It writes a short page with a required list of ideas it did not build. Each idea becomes a body on the map and stays until someone builds it, files it, or kills it with a reason. One supervising seat, Prime, gets a deterministic digest of what changed and a ping when something needs a manager.

### Juniper's answers (2026-12-09)

1. **"C[1,2,6,9]" means both.** A tangent can be suggested by several sessions on their own (agreement), and a tangent can have nested sub-ideas. The map draws one tangent body with a thread to every galaxy that parked it, and its sub-ideas as small bodies orbiting it.
2. **The handoff budget adapts to the kind of work.** See "Budget" below.
3. **Issue #4675 is fixed in this PR.** The fix is for the map's overlap panel (the red threads and their chance floor) only. Prime's `same_file` flags do not use the red threads: they come from the edit log (`edits.jsonl`). Pair counts can still hide overlap that clusters on a few pairs (issue #4811), so the panel never says the threads are "no more than chance".

### Decisions that replace older text

- **No Agent SDK.** A worker is a plain interactive `claude` in a new cc-* tmux server, started the same way Resume starts one (`resume.py`). It runs on Juniper's subscription, so the billing question from "Missing questions" 2 no longer blocks anything. The full history is the transcript file on disk, which `snapshot.py` already parses; the handoff page points into it by session id and message uuid.
- **Delivery into a session is tmux `send-keys`.** Claude Code has no command that sends a prompt to a running interactive session (checked `claude --help`, 2026-12-09). The control plane types the text into the session's cc-* pane, prefixed `[from <actor>, command <id>]`. That text lands in the transcript as a typed turn, so every delivery is logged. Delivered does not mean read. Sessions outside tmux cannot receive.
- **Prime talks to workers with Claude Code's own cross-session SendMessage when it wants a conversation**, and records what it sent with `scripts/universe log message`. The control plane's message route is for scripted, at-most-once delivery.

### Pieces

| Piece | Where | Does |
|---|---|---|
| Coordination log | `~/.orion/dev-universe/log.jsonl` (mode 600) | Append-only. Edit events are not here: they go to the edit log. Every event below is one line: `{v:1, id, at, kind, actor, authority_class, command_id?, session_id?, ...}`. |
| Edit log | PostToolUse hook `scripts/hooks/dev_universe_edit_log.py` (Edit, Write, MultiEdit, NotebookEdit) | Appends `edit` events to `~/.orion/dev-universe/edits.jsonl`: session, absolute path, repo-relative path, time. Feeds the same-file flag. Past 5 MB the file moves to `edits.jsonl.1` (one old file kept). Does nothing before install (no `control.token`) or when a kill switch is on. |
| Budget hook | UserPromptSubmit and PostToolUse hook `scripts/hooks/dev_universe_budget.py` (after a tool call it checks context only, issue #5229) | Counts typed prompts and context use for this session. Text the control plane typed (a `[from ...]` message, a `[flag ...]` ping, a successor's or Prime's first prompt) is not counted; the handoff record keeps it as `machine_prompts`, with the `window`, `reason` and `context_latched` behind the trigger. Past budget, it adds a note to the turn telling Claude to hand off. Never blocks the prompt. |
| Control plane | `orion/dev_universe/control/`, systemd user unit `orion-dev-universe-control`, 127.0.0.1:8791 | Spawns, delivers, records handoffs and tangents, computes flags, serves the digest. Loopback only. The daemon writes `control.token` at start, so both hooks stay silent until it has run once (Orion's containers have none). `install.sh` and `install.sh --check` end by proving `GET /health` answers. Writes need the token in `~/.orion/dev-universe/control.token` (mode 600). |
| CLI | `scripts/universe` (runs `python3 -m orion.dev_universe.control.cli`; not `du`, which is the disk-usage command) | What a session runs: `handoff new`, `handoff submit`, `tangent resolve`, `blocked`, `scope`, `log message`, `digest`, `prime start`. Talks to the control plane. When the control plane is not running (no token, connection refused, 503) every command prints one line, "control plane not running: install with orion/dev_universe/systemd/install.sh" (plus "your page is saved at <path>" for a submit), and exits 2. It acts as `session:<id>` from `CLAUDE_CODE_SESSION_ID` (or `--session`), as `prime` in the Prime seat, or as `juniper` with `--actor juniper`. It does not change folder, because `handoff new` writes the caller's worktree into the page. |
| Map | `snapshot.py`, `serve.py`, page | Joins handoff edges into galaxies, draws tangent bodies, proxies three read-only GETs of the control plane. The snapshot stays `orion.dev_universe.snapshot.v1`: it only adds keys (a session's `handoff_from`, bodies of kind `tangent`, `sources.coordination_log`). |

### Budget (adaptive)

A session's kind is read from its own edits so far, with no word lists:

| Kind | Rule | Prompt budget |
|---|---|---|
| design | At least half the files it edited are `.md` under `docs/` | 4 |
| build | It edited code or config, and design does not hold | 7 |
| unknown | No edits yet | 5 |

A session hands off at its prompt budget or when context passes 60%, whichever comes first. Context use is the last assistant message's `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`, divided by the window: 1,000,000 when the model id ends in `[1m]` or the session already went past 200,000 tokens, else 200,000 (`DEV_UNIVERSE_CONTEXT_WINDOW` overrides). The second rule is needed because transcripts never carry `[1m]` in the model id (checked 2026-12-09), yet many turns run past 200,000 tokens, which only the 1M window allows. The window is an assumption; the token sum is measured. (The 60% rule is superseded by issue #5229: the limit is now a token count, 250,000 since 2026-12-22.)

The hook nudges only a session in a managed cc-* tmux: `TMUX` is set and its socket's file name matches `^cc-[A-Za-z0-9_-]+$`. Those are Juniper's wrapped interactive sessions, Resume, and the successors and Prime seat the control plane starts. A bare terminal, a script, or `claude -p` under any other tmux is counted but never nudged. It also nudges only when `GET /health` on the control plane answers within 0.3 s, since the handoff it asks for needs the control plane. Once the context trigger fires for a session it stays fired (read from the highest context count in its transcript), even after a compaction. The hook applies to interactive sessions only. It also skips headless runs (`claude -p`) and any session with `ORION_DEV_UNIVERSE_HANDOFF=0`. The Prime seat is not skipped: the control plane starts it with `ORION_DEV_UNIVERSE_SEAT=prime`, and the hook gives it kind `prime`, budget 10 prompts. The whole feature turns off with the file `~/.orion/dev-universe/handoff.off`. It ships on. After the first nudge the hook repeats it at most every second prompt, so a session in the middle of a hard step is reminded, not nagged.

Every handoff logs its kind, prompts used, and context share, and `facts_source`: `hook_state` (the budget hook's state file), `transcript` (read from the predecessor's transcript with `budget.py` when the hook left no state), or `none` (no transcript found). The eval (`orion/dev_universe/evals/run_handoff_eval.py`, read-only) prints how many prompts each successor spent before its first new edit. That is the rework number that tunes the budgets.

### Handoff, in order

1. The budget hook tells the session to hand off. (Juniper or Prime can also ask: `POST /sessions/{id}/handoff` types the same instruction into the session.)
2. The session runs `scripts/universe handoff new` from its worktree root. It prints a page path, `~/.orion/dev-universe/handoff/<lineage>/<n>.md`, prefilled: frontmatter, the five headings, and the open tangents of this lineage with their ids, so the session can second or extend one instead of writing a copy.
3. The session fills the page and runs `scripts/universe handoff submit <path>`. The control plane checks the five sections, parses the tangents, writes the new tangent ids into the page, and spawns the successor: a new cc-* tmux in the same folder running `claude -- "<short prompt>"`, with `ORION_DEV_UNIVERSE_SPAWN=<spawn id>` in its environment. The page stays on disk. The prompt points to it: "You are continuing lineage <L> after a handoff. Read your handoff page first: <absolute page path>. Then continue from its Doing and Open sections." The `--` keeps a prompt that starts with `-` from being read as an option. The folder is passed to the shell (`cd -- <folder>`), never to tmux `-c`, because tmux runs `#(...)` in a `-c` folder name. The folder must be the main checkout or an Orion-Sapienform worktree (its root holds a `.git`), and it must exist; a Prime-seat handoff always starts in the main checkout. About 2 s after launch the control plane checks that the session still runs. If claude already exited, it logs `handoff_failed` (with the pane's last output when tmux still has it), answers 502, puts the page back as written, and parks nothing. Any other error during the spawn does the same, and stops the tmux it started. Only then does it log `handoff`. A page hands off once. A second submit of the same page by the same actor gets the first result back (`repeat: true`); by another actor it is refused (409).
4. The successor's SessionStart hook (`dev_universe_poke.py`) sees that variable and logs `session_bound` {spawn id, session id}. That closes the edge `handoff_from`.
5. The snapshot joins the successor to its predecessor's galaxy, the same way it joins compaction lineage today.
6. The predecessor is not killed. Its pane says the handoff happened; Juniper closes it.

A page missing a section, or with a tangent line that does not parse, is refused with the reason. Nothing spawns. A page file over 64 KB is refused. A `POST /sessions` prompt, its extra args and its folder must fit in 12,000 bytes, under tmux's command limit (about 16 KB).

### Tangents

The "Suggested but not done" section takes three line shapes:

```markdown
## Suggested but not done
- new: Retry the Hub tab on 502 — transcript:<session>#<uuid>
- t-3f9a1c: Retry the Hub tab on 502            (seconds an open tangent: agreement)
  - sub: Show "warming up" instead of an error  (a nested sub-idea of the line above)
```

- `new:` parks a tangent and gives it an id `t-<6 hex>`.
- `t-<id>:` adds this session to that tangent's `parked_by` list. Matching is by id only, never by similar words.
- An indented `sub:` line under either adds a sub-idea. A sub-idea is itself a tangent with a `parent`, so it can be resolved on its own.
- After the handoff, the page shows each new id: `- new:` becomes `- t-<id>:` and `  - sub:` becomes `  - t-<id>:`, so a successor can second a sub-idea too. Lines and `## ` headings inside HTML comments are ignored, the same as when the page is checked.

Tangent events in the log: `tangent_parked`, `tangent_seconded`, `tangent_resolved`. A reducer (`control/tangents.py`) folds them into current state. A tangent leaves the map only through `scripts/universe tangent resolve <id>` with one of: `--built <PR number>`, `--filed <issue number>`, or `--killed "<reason>"` (an empty reason is refused). `--built` and `--filed` need authority `coordinate`, so Prime can use them. `--killed` needs `execute`, so only Juniper or a session can drop an idea; Prime's token is refused. A parent with open sub-ideas can still be resolved; its open sub-ideas stay on the map, re-parented to the galaxy.

On the map a tangent is a body of kind `tangent` (amber). It has a thread to every galaxy in `parked_by`. The snapshot also lists those galaxies in `galaxies`, which covers a parker outside the window whose lineage is still on the map (for example a predecessor whose successor took over). Its sub-ideas orbit it. Three or more sessions on one tangent draws it larger.

### Prime seat

- **One seat.** `scripts/universe prime start` starts `claude` in a cc-prime-* tmux in the main checkout with `--append-system-prompt` naming its role: observe, propose, coordinate; never merge; act only through `scripts/universe`. The control plane records the seat's tmux name in `prime.json`. A second start is refused while the seat runs. The seat runs with `ORION_DEV_UNIVERSE_SEAT=prime`. When Prime's own budget runs out it hands off like any worker (kind `prime`, budget 10 prompts or 60%), and the seat follows the successor.
- **Digest, no model call.** `GET /digest?since=<cursor>` returns, since Prime's last read: handoffs, new and resolved tangents, open flags, live sessions by state, and blocked sessions. `scripts/universe digest` prints it. Only Prime's own read logs `prime_read` with the new cursor; anyone else passes `--mark-read` to move it. `GET /digest` itself never moves the cursor, so the map's proxy of it is a plain read. Prime reads it at its own handoff and when pinged.
- **Flags.** The control plane checks every 15 s and raises a flag once per cause. Each check reads only what is new: `edits.jsonl` from a remembered byte offset (keeping the last 10 minutes of edits in memory), and one cached fold of `log.jsonl` (`control/fold.py`: tangents, bindings, handoffs, Prime's cursor, command ids, raised flags) advanced from its last offset:
  - `same_file`: two different live sessions edited the same file within 60 s. Same absolute path means one checkout (`clobber`); same repo path in two worktrees means a later merge conflict (`merge`). A predecessor and its successor in one handoff lineage are not flagged. The same file and pair is flagged again only after 10 minutes.
  - `blocked`: a session ran `scripts/universe blocked "<reason>"`.
  - `scope_change`: a session ran `scripts/universe scope "<new scope>"`.
  - `tangent_parked`: a handoff parked a new tangent.
  - `spawn_unbound`: a spawn logged no `session_bound` within 60 s. Claude is up but never ran a turn, for example at the "Do you trust the files in this folder?" prompt. Raised once per spawn. `POST /handoffs` refuses (409) a successor folder whose hook cannot bind, with "merge main into that worktree first", and refuses a second handoff from a session whose earlier successor's tmux still runs. After a successful submit the server writes `budget/<session>.handed_off`, and the budget hook goes quiet for that session (issue #4880). Only spawns into a checkout whose own poke hook logs `session_bound` (`binds: true` on `spawned`) are checked, so a worktree on an older branch is never flagged.
  - `edit_gap`: `edits.jsonl` rotated twice between two checks, so the unread end of the older file is gone. The flag gives the byte offset where reading stopped, so a missed `same_file` can be traced. The tail knows a file by its inode plus its first line, because a deleted file's inode is often reused. A file cut short in place, with `.1` the file it already finished, is read again from 0 with no gap.
- **Health.** `GET /health` reports `flag_ticks`, the checks finished since start. `install.sh` waits for at least one, so "installed" means the flagger has read the logs once.
- **Ping.** A flag is typed into Prime's pane as one line: `[flag same_file] run: scripts/universe digest`. At most one ping per 60 s; flags in between join the next digest. When no Prime seat runs, flags are logged and wait.
- **Authority.** Every write carries `command_id`, `actor` (`juniper`, `prime`, `session:<id>`, `hook`), and `authority_class` from the October doc. Prime's token allows `observe`, `propose`, `coordinate`: digest, message, ask a handoff, park or second a tangent. Spawning a worker other than a handoff successor, and resolving a tangent as `killed`, need `execute` (Juniper, or the session itself for its own handoff). `POST /handoffs` needs `coordinate`, and the actor must be the page's own session (`from_session`), Juniper, or Prime for its own seat's handoff. Nothing in the API merges, pushes, or closes a PR. A repeated `command_id` returns the first result and does nothing again. A `command_id` belongs to one route, one actor and one token: reuse by another is refused (409). Only a success is remembered. A refusal (4xx) is given before anything changes, and a server failure (5xx) is transient, so a retry with the same id runs again. `scripts/universe handoff submit` makes its `command_id` from the page path and text. A successful submit rewrites the page, so a retry after a timeout carries a new id; the page check above returns the first result, so it never starts a second successor. A session id is letters, digits, `_` or `-` (at most 80), so an actor cannot fake a `[from ...]` header. A session and Prime post `blocked`, `scope_change` and `message_sent` only for their own session; Juniper may name any.

### Control plane API (127.0.0.1:8791)

- `GET /sessions`: snapshot sessions plus live state and `handoff_from`.
- `POST /sessions` `{prompt, folder, from_node?}`: spawn a worker (execute).
- `POST /sessions/{id}/message` `{text}`: type into the session's pane, at most once per `command_id` (coordinate).
- `POST /sessions/{id}/handoff`: type the hand-off instruction (coordinate).
- `POST /handoffs` `{page_path}`: validate a page, log it, spawn the successor (coordinate; the page's own session, Juniper, or Prime for its own seat).
- `GET /tangents`, `POST /tangents/{id}/resolve` (built or filed: coordinate; killed: execute).
- `POST /events` `{kind: blocked|scope_change|message_sent, ...}`.
- `GET /digest?since=`, `GET /events?since=` (SSE when `Accept: text/event-stream`).

Every POST needs the header `X-DU-Token`, `command_id`, `actor`, `authority_class`. Every route, GET included, refuses a Host other than `127.0.0.1:8791`, `localhost:8791` or `[::1]:8791` (the port it listens on), so a web page that rebinds its name to loopback gets 403. GETs need no token. The map server (8790) proxies only `GET /tangents`, `GET /digest` (a GET never moves Prime's cursor) and `GET /events` (JSON, never the SSE stream), as `/control/tangents`, `/control/digest` and `/control/events`. It passes on only `status` and `since`. A down control plane answers 503 with a reason. Each needs the pairing cookie, like `/term`, because the digest and events carry blocked reasons and message text; an unpaired request gets 401 JSON and reaches nothing. Hub does not read them today; a server-side reader would need the cookie. Hub never proxies `/term`, `/term/ws`, `/pair`, `/resume`, or any control-plane POST.

### Issue #4675 fix

`overlap_baseline` deals each session its k distinct files from the remaining pool one session at a time, and retries only that session, instead of reshuffling everything. When a session still cannot be dealt k distinct files, the trial falls back to a per-pair hypergeometric expectation and says so in `method`.

### Non-goals (this PR)

- No auto-merge, push, or PR close from any API.
- No Orion write path. Orion stays out of this PR (Patch 4, issue #4250).
- No fuzzy matching of tangents by words.
- No killing of the predecessor session.
- No Agent SDK, no API key.
- No Hub write route to the control plane.

### Acceptance checks (this PR)

- `pytest orion/dev_universe/tests` passes, including: budget kind and trigger; page validation refuses a missing section; tangent reducer (new, second, sub, resolve by each reason, empty kill reason refused); same-file flag within 60 s and not at 61 s; repeated `command_id` does nothing twice; Prime's token refused for `execute`; map server proxies no control-plane POST; Hub has no route to `/term`, `/resume` or the control plane POSTs.
- Seeded test: two sessions edit one file and share a PR. The digest names both and the `same_file` flag.
- `run_snapshot_eval.py` on athena prints `overlap_baseline.status == "ok"` (issue #4675).
- Live smoke on athena (`orion/dev_universe/evals/handoff_live_smoke.py --yes`; it refuses without `--yes`): a throwaway worker in a scratch worktree submits a page with one `new:` tangent; the successor starts in tmux, logs `session_bound`, appears on the map in the same galaxy within 10 s, and the tangent body shows. The tangent is resolved `--killed "smoke"` and leaves the map.

## Prime finds and tells one session (2026-12-23)

Juniper asked for this on 2026-12-23. She had about 30 terminal windows open, and had to search them to tell one session "merged, awaiting deploy". Where this section disagrees with older text, it wins.

- **She talks to one window, the Prime seat, in her own words.** Prime runs `scripts/universe tell`. No other session is read, asked or woken.
- **Finding costs no model call.** The owner is the session that touched the PR last, or its newest live successor when the handoff came after that touch. Following every handoff was tried first and was wrong for about one PR in four, because sessions hand off and then keep working. More than one match, none, a last toucher that cannot be told, or a map that cannot be trusted sends nothing. Prime then shows her the candidates and asks; it does not choose one itself.
- **Typing is guarded.** Never into a dialog, never onto a draft, and Enter goes separately, because Claude Code reads an Enter that arrives with long text as part of a paste. The box must hold exactly the message before Enter and be empty after it. All were seen on real sessions on 2026-12-23.
- **A parked tangent no longer pings Prime.** It was 421 of the first 487 flags, and each ping is a full model turn. It stays in the digest.
- **Prime passes on her exact words and adds nothing.** News of a merge is not a yes to a deploy. Her yes to a deploy may go through Prime when it is her exact words and names the service (her decision, 2026-12-24). It covers that service, once.
- **Not built:** Prime noticing a merge by itself.
