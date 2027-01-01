# Claude universe (sketch)

A 3D map of recent Claude Code and Cursor sessions, the work they touched, and where that work overlaps. A sessions table lists the same sessions as rows, with a button that gets you back into each one.
Design: `docs/superpowers/specs/2026-12-02-claude-prime-universe-design.md`.

## Run it

It runs as a systemd user unit on athena, from the primary main checkout. Install or update it after a merge:

```bash
orion/dev_universe/systemd/install.sh            # --replace also stops a hand-started server on the port; --check changes nothing
```

The unit restarts the server when it fails, waiting longer each time (5 s up to 5 min). Without linger, a user unit stops when athena's last login ends; the installer prints the one `sudo loginctl enable-linger athena` command when linger is off. Logs: `journalctl --user -u orion-dev-universe`.

By hand, from the repo root:

```bash
PYTHONPATH=. .venv/bin/python -m orion.dev_universe.serve --host 100.92.216.81 --port 8790 --allow-host athena
```

Then open `http://100.92.216.81:8790/` (map) or `http://100.92.216.81:8790/sessions` (table) from any machine on the tailnet. Use `--host 127.0.0.1` to keep it on the host only.

It must run on the host. It reads `~/.claude/projects/*Orion-Sapienform*/*.jsonl` and `~/.cursor/projects/*Orion-Sapienform*/agent-transcripts/`, which no container can see.

## Sessions table

`/sessions` lists the newest 100 sessions (filter by words, by Claude or Cursor, by running, by saved names that still have a live tmux pane, or by ended; up to 1000). Each row has the title, source, state, last typed (the last prompt she submitted, relative and in Mountain time), start time, worktree and branch, model, prompt count, PRs (with state) and issues, Claude Code's cost estimate (not a bill, never summed), and the last prompt. Last typed is not last active: a session file can keep changing while she has not typed. A session with no typed prompt sorts on last activity. If the prompt ledger cannot be read, the table says unread, not never typed. If no on-screen set is saved, the on-screen filter says so. The data is `/sessions.json`, open like `/snapshot.json`.

The last column gets you back in:

- **Open**: the session runs in a cc-* tmux server. Opens the browser terminal, as on the map.
- **Resume**: the session has ended. Starts `claude --resume <id>` (or `cursor-agent --resume <id>`) in the folder it ran in, inside a new cc-* tmux server with the same tmux config as the shell wrapper, then opens the terminal on it. The tmux server runs in its own systemd scope, so restarting the map server does not kill it. Resume is refused, with the reason on the row, when the session is already running, when its folder is gone (a removed worktree), or when a Cursor chat was made in the Cursor app (cursor-agent can only resume its own chats). Resume needs a paired browser, the exact Origin, an allowed Host, and a page token from `/sessions/token`; it is a POST, so a link or an image cannot start a session. Every launch is written to `attach.jsonl` as `resume_launch`.
- **Headless runs** (`claude -p`, entrypoint `sdk-cli`; most are Orion's PR keep-up runs) are hidden by default; the "show headless runs" filter brings them back with an amber "headless" badge. They have no Resume button: their tool denies (`--disallowedTools`) sit on the original command line, not in the transcript, so a resume would start a new interactive session with wider tool rights. Copy command still works if you mean it.
- **Linger**: the server reads athena's linger setting at start. While it is off, every Resume row says that a resumed session stops when athena's last login ends.
- **Copy command**: always there. The plain shell line, for example `cd /mnt/scripts/Orion-Sapienform-sky && claude --resume <id>`.

**Titles.** Claude: the `/rename` title, then Claude Code's own generated title (`ai-title` records), then the first typed prompt. A headless run (`claude -p`, such as a PR keep-up run) is named by the PR it worked on. Cursor: the cursor-agent chat name, unless it is the default "New Agent", then the first prompt. Each row says where its title came from.

**Freshness.** A new or ended session shows up after the next rebuild. The Claude Code `SessionStart` and `SessionEnd` hooks (`scripts/hooks/dev_universe_poke.py`) touch `~/.orion/dev-universe/poke`, and the server also watches the transcript folders' mtimes (Cursor has no hooks). It checks every 2 seconds and rebuilds the snapshot, reusing GitHub titles from the last fetch (`github.json`, one TTL). Rebuilds are at least 4 s apart (`WATCH_MIN_REBUILD_SECONDS`), and GitHub is asked at most once per TTL (120 s by default) because titles come from `github.json`. On 2027-01-01 a rebuild on athena took 59 seconds: 30 seconds for the shuffled overlap baseline, 19 seconds to read the current branch of 391 worktrees, and 9 seconds to look up rename titles. Readers of `/snapshot.json` and `/sessions.json` keep the last finished snapshot while a rebuild runs. Hub waits 8 seconds, so a reader that waited for the rebuild made Hub say the map was unreachable. The sessions table, Hub's Sessions tab, and Hub's Work in play card print the snapshot age. The daily work-in-play page prints the snapshot time and the age from now. The Work in play card uses the snapshot from the morning write, so later in the day it can look older than Hub's Sessions tab. `/sessions.json` also asks tmux which panes were started with `--resume`. On 2027-01-01 athena had 1936 `cc-*` sockets, and that scan asked 1936 tmux processes, 16 at a time, in 1.3 seconds. The scan is cached for 3 seconds, the same TTL as the live pane list, so two readers in that window share one scan. A Resume click still asks tmux again.

**Hub.** Hub's **Sessions** tab shows the same table. Hub reads `/sessions.json` on its own server (`HUB_DEV_UNIVERSE_URL`), because Hub is https and this server is plain http, and a browser blocks that mix. Open and Resume in Hub open this server's `/sessions?focus=<id>` page in a new tab, where you click again: Hub never proxies `/term`, `/pair`, `/sessions/token` or `/resume`, and a cross-site link does not carry the pairing cookie. The 3D map frames in Hub only when Hub is opened over http. Hub listens on every interface, so its sessions route answers only loopback clients (`tailscale serve` forwards Hub's https address to 127.0.0.1) and Tailscale addresses, the same rule the map server keeps; a LAN address gets 403.

## The terminals that had a window

A dropped connection kills the laptop windows. The Claude sessions keep running on athena. While at least one cc-* window is attached, the map server writes that set to `~/.orion/dev-universe/on-screen.json`, about every 15 seconds. An empty set freezes the last names instead of clearing them, so a drop does not erase the save. Opening one window after a drop does not erase the other saved names while those sessions still run. Closing one window while others stay open drops that name. Run the list and restore commands on athena.

```bash
scripts/universe on-screen                 # the saved set, newest last-typed first
scripts/universe on-screen save            # write the set that has a window now
scripts/universe on-screen restore         # numbered list; pick one, and the list comes back
scripts/universe on-screen restore --all   # one carbon-x1 window per saved session still running
```

If the prompt ledger cannot be read, the restore list says unread, not never typed. A tmux server that does not answer is named on that list. The sessions table filter **on screen, still running** shows saved names that still have a live tmux pane. A saved name whose session has ended stays on the restore list as gone, and is absent from that filter. A name leaves the save when its window is closed while another window stays open, or when its tmux server is gone. A server that times out is treated as still there, so a slow scan does not drop it. Closing every window keeps the last set.

## Which terminals Juniper last typed in

```bash
scripts/universe touched                      # open terminals she typed in during the last 5 days, newest first
scripts/universe touched --days 2             # another window
scripts/universe touched --orphans --days 5   # the rest: not typed in for 5 days, or never
```

The ledger is Claude Code's own `~/.claude/history.jsonl`: one line per submitted prompt, with its time and session. Nothing writes a second copy, so it covers the months before this command existed. The sessions table uses the same ledger for **Last typed**. Slash commands and `exit` count as typing. These do not: text the control plane typed (`MACHINE_PREFIXES` in `control/budget.py`), and a prompt given on the command line (`claude "..."`), because other sessions start sessions that way. If she starts one like that herself, it counts from her next prompt.

"Open" means a live cc-* tmux pane, including one where Claude has ended and the brief is still up (`ended`). `claude --bg` sessions with no terminal are not listed. It only lists. It closes nothing, and a terminal she never typed in can be a handoff successor that is working (`busy`). A terminal's session is found from Claude's live list, its own session file (also when the session was parked in the background), a `claude attach <id>` command line, and the `ended/` files. When none of those settles it, the terminal is listed as "could not be matched to a session", never as "never typed in"; a Cursor pane lands there too. The hook keeps the ids a terminal had before a `/clear`, but only in terminals started after that hook was installed, because a tracker runs the text it started with (`keeps=was` in the `ended/` file marks one that does). In an older one, `/clear` makes it read as never typed in until the next prompt, and both lists say how many of those there are. The output also gives the age of the newest prompt in the ledger: if Claude Code stops writing that file, only its age shows it. The ledger names sessions, not terminals, so two terminals on one session show the same time and name each other. A terminal whose tmux server does not answer is named at the top, because it is in no count. A ledger with no readable line is an error, and more than one unreadable line is said out loud. `--orphans` ends with how many prompts were not counted as her typing. `--json` gives the same rows with session ids. It needs no control plane.

## Closing old terminals

```bash
scripts/universe close-old [--days 5]    # lists the ones that look safe to close, and the rest with the reason. Closes nothing
scripts/universe close-old --yes <code>  # closes that list. The code is printed by the list
scripts/universe close-old --yes <code> --only <name> <name>   # just these from it. The same code still works for the rest
```

A terminal is safe when she has not typed in it for that long and all of this holds:

- Claude in it is `idle` or `ended`, and no window is showing it.
- No transcript tied to it, its subagents' included, has a dated line inside the window. So nothing worked there without her either.
- Those transcripts link to no pull request that is open now (`/pull/<n>`).
- No checkout it ran in, or named in a tool call, has uncommitted files or commits that are on no remote. The shared primary checkout is not judged, because what is unsaved there says nothing about one session.
- No other terminal shares a session with it, and every pane in it is safe.
- It is not the Prime seat or the terminal running the command.

A check that cannot be made keeps the terminal open. When her prompts, Claude's own list, GitHub, the worktree list or the Prime seat file cannot be read, the command stops and judges nothing. A GitHub answer that names no open pull request counts as not read. The activity rule also covers the `/clear` gap above: a `/clear` inside the window leaves a newer transcript, or none, and both keep the terminal open.

`--yes` takes only the newest list (`~/.orion/dev-universe/close-plan.json`) and judges each terminal in it again. Right before it stops each one it looks once more for a window, a changed transcript, or another session. One that changed stays open and is named, and the command exits 1. It counts a terminal as closed only when tmux says the server is gone. Each run adds one line per terminal to `~/.orion/dev-universe/close-old.jsonl`: closed or kept, the reason, the time, the session id, whether Claude had already ended, and whether there is a brief. When that file cannot be written at the start, nothing is closed. When a write fails later, the run stops there and says how many it really closed. Each closed terminal gets the brief a normal exit leaves (`ended/<name>.brief.txt`), and one that was there already is kept, unless it is about an older session of that terminal. The saved row, the record and the brief then all name the session with the newest activity. One that could not be written is named. The conversation stays on disk, and a saved row keeps it in `claude-reopen` for 3 days, for the session with the newest activity.

What it cannot see: a prompt typed but not sent, and work in a folder that no tool call names by its full path. A folder that was only looked at also counts, so some terminals stay open for nothing.

## What you see

- **Claude Prime**: the gold node in the centre. It does not run yet. Its panel shows repo-wide counts fetched from GitHub (open issues, issues waiting on Juniper, open PRs), labelled as repo state, not Prime's work.
- **Galaxy**: one session, or a chain of sessions joined by compaction or a fork. Blue galaxies are Claude Code sessions; teal ones, labelled "Cursor ·", are Cursor agent sessions. Cursor sessions are not in Claude Code's live list, so they do not pulse; the sessions table shows them running when they were resumed into tmux. The galaxy's distance from Prime grows with how long ago it was last active.
- **Bodies orbiting a galaxy**: worktrees it worked in (green), PRs it linked (violet), specs it edited (blue), and issues it filed (orange). The issues are its parked findings.
- **Gold threads**: a body shared by two galaxies. **Red threads**: two sessions in different galaxies that edited the same files. The panel shows how many files they share and the Jaccard value behind the brightness. The panel also says, for the snapshot on screen, whether pairs sharing one file and pairs sharing two or more are more common than chance. Each snapshot computes that by dealing the same files out again at random between sessions 200 times (`overlap_baseline` in `snapshot.py`). Every session keeps its number of files. Sessions take their turn biggest first, and each draws its files one at a time from what is left. If a draw gives a file the session already has, only that draw is retried. So one file edited by many sessions no longer blocks the deal (issue #4675). If a session still cannot get enough distinct files, that one trial is drawn per pair from the hypergeometric chance instead (two sessions picking files at random from the same distinct files). That fallback ignores how popular a file is, so it reads chance as lower. The result names how it was made in `method` (`deal`, `deal+hypergeometric` or `hypergeometric`) and counts fallback trials in `trials_hypergeometric`. When there is no baseline at all, the panel says "No chance floor computed" and that one shared file can be a coincidence; it never shows overlaps as checked when they are not.

Controls: drag to orbit, scroll to zoom, and W/A/S/D/Q/E to fly (Shift for speed). Click a node to fly to it and open its panel. **Dock** adds the node to the tray. **Copy context for Claude** copies pointers you can paste into any session: transcript paths, PR and issue numbers, spec paths. **Board** flattens the map into a top-down view.

## Opening a live session

Live sessions pulse on the map. The session panel says **Live**, with the session's status (idle or busy).

A session started with plain `claude` on athena now runs inside its own tmux server (`cc-<worktree>-<4 hex>`), so it keeps running after the SSH window closes. Its panel has an **Open this session** button, which opens a browser tab attached to that exact session. You type and it answers. Closing the tab only detaches.

- Setup, once per user: `scripts/install_claude_tmux.sh`. It adds a managed block to `~/.bashrc` and writes `~/.config/orion/claude-tmux.conf`. `--uninstall` removes both. It backs up `.bashrc` first. Run it again after this wrap changes, after a merge, or after the checkout moves. A tmux server already running keeps the conf it loaded at start. Kill that server, or start a new session, to pick up the new conf. athena is on tmux 3.4. The installer refuses tmux older than 3.4. The block records that checkout as `__orion_cc_repo`, so the resume list and the exit brief can import the helper. The inlined shell has no other path back to the repo. If that checkout is gone, the list prints one line, `claude-tmux: session brief helper missing (re-run scripts/install_claude_tmux.sh)`, and falls back to the tmux name. Run the installer again from the checkout you use now.
- Escape hatch: `CLAUDE_NO_TMUX=1 claude`, or `command claude`. Scripted calls (`-p`, `--version`, subcommands) and shells without a terminal are never wrapped.
- Reopening from a terminal: `claude-reopen` (or `claude-resume`) lists the 20 Claude sessions in tmux with the newest activity, and says how many there are. `claude-reopen <words>` searches all of them: each word must be in the title, name, folder or last prompt. Without the Python helper it falls back to names and folders, with nothing left out. The state word is `waiting` (running, no window), `open` (running in another window; joining shares the screen), `brief` (Claude has ended, the brief is on the pane, and the pane is still alive), `ended` (the pane is dead, even when brief flags are still set), or `closed` (ended in the last 3 days). The menu prints `brief` as "ended, brief on screen". The label is the session's `/rename`, or its first prompt. The row also shows the tmux name and folder. A second, indented line shows the last prompt when it differs, and `open PRs: N` when the map snapshot has any pull request still open or still a draft. Picking a `brief`, `waiting`, or `open` session attaches, so you can read the brief and press r. Picking an ended or closed one runs `claude --resume <id>` in its folder. If that resume fails, the saved row stays in the list. An SSH login prints one line with the counts. A brief pane counts with the ended sessions, not as a session that is still running with no window.
- Leaving names the session. When `claude`, `cc` or `claude-reopen` hands the shell back, it prints `Left cc-main-1a2b (ended). Resume: cd <folder> && claude --resume <id>`, or `Left cc-main-1a2b (still running). Back in: cc cc-main-1a2b` after a detach.
- `cc <bit of the name>` opens a running session. `r` on its brief pane resumes here too. `cc` alone lists the open terminals you typed in during the last 5 days. The block used to leave `cc` to a hand-written function in `~/.bashrc`; a reinstall puts the block at the end of the file, so this one wins and the old one can be deleted.
- When Claude exits, its tmux pane stays. **Enter** leaves. **`r`** resumes that session now when a shell is in `claude` or `claude-reopen`: the same `claude --resume <id>` in the saved folder, inside a new tmux wrap. The flag is a small file, `ended/<name>.resume`. The saved row is written back without that flag before Claude starts, and `.briefed` is cleared, so a failed resume stays listable. A browser-only tab has no shell waiting, so **`r`** there only closes the pane and leaves the flag file. The next list drops that flag, plus a leftover `.showing` or `.briefed`, for a closed row (no live tmux socket). The row stays listable in `claude-reopen`. A readable brief is written to `~/.orion/dev-universe/ended/<tmux-name>.brief.txt` even when the session id was not saved. It names the rename, prompts, workstream, handoffs, specs, issues, and PRs. Open and draft PRs get an Orion review line: `no thread` when Hub has no thread, `N/3` plus Hub's status when it does (`1/3 asked`), `post-merge` after a merged review was filed, `unavailable` when Hub does not answer, and `skipped` past the five the brief asks about. The brief also says when the map snapshot was built (`snapshot: <time>`), or `snapshot: missing`, or `snapshot: no row for this session`. The ended pane shows the brief. When the file is longer than the pane, the pane prints `(showing N of M lines)` and the full path; the rest of the text stays in `ended/<tmux-name>.brief.txt`. The first pane death writes Claude's exit status, renames the window to the session name (so the dead-pane fallback path is right for a session started before the window was named), and respawns the brief. A later death does not rewrite that status and does not respawn. `.showing` and `.briefed` are touched before the respawn, so a second death during the respawn keeps the first status and does not respawn again. If the respawn fails, both flag files are removed. Hooks in `scripts/claude_tmux_hook.sh` still save the id, folder, end time and exit status next to it. Plain `claude` returns Claude's own exit status when you leave. Resume does not.
- Sessions started before this change are live, but they cannot be opened. Their terminal is a window on another machine.
- Claude Code background sessions (`claude --bg`) are listed but not opened.

**Key.** The terminal is a real shell into a Claude session, so it is locked. Pair a browser once with `/pair?key=<key>`. The key is in `~/.orion/dev-universe/key` (mode 600). Deleting that file rotates the key while the server runs: every browser must pair again, and every open terminal closes within 2 seconds. Two browsers can attach the same session at once, as with two tmux windows; the panel shows "also open in N other window(s)". Whatever any attached browser types lands in the transcript as Juniper's own turn, so every attach and detach is appended to `~/.orion/dev-universe/attach.jsonl` (mode 600) and printed: time, tmux session, browser (User-Agent), address, Origin, how many other browsers were attached, and why it detached (`browser_closed`, `key_rotated`, `session_ended`). Never mount this folder into a container: it holds the key. Every request must carry an allowed Host header. The terminal websocket also needs the exact Origin (scheme, host and port) and a 10-minute token that only the `/term` page carries. Only `cc-*` tmux servers can be attached, and their tmux prefix key is off, so a browser cannot open a plain shell through tmux. Third-party scripts are vendored in `static/vendor/`; nothing loads from a CDN.

Live state comes from `claude agents --json`, joined to tmux panes by process id (`live.py`). The `brief` word is for the terminal list. The map's `live.json` keys off those `claude agents` process ids, so after Claude exits the map does not show Open for that session: the brief pane is not a Claude agent.

## Data and privacy

The map and table are read-only. The only writes are `~/.orion/dev-universe/snapshot.json`, a parse cache, a GitHub title cache (`github.json`), the poke file, the attach log, and the on-screen set (`on-screen.json`). None is committed. Resume is the one action that starts something: a `claude` or `cursor-agent` process in tmux.

Anyone who can reach the server can read three routes without pairing: `/snapshot.json`, `/sessions.json` and `/live.json`. They carry prompts (cut to 200 characters), folders, branches, transcript paths, cost estimates and the resume shell command. Hub's Sessions tab re-serves `/sessions.json` to loopback and tailnet clients. For headless runs (`claude -p`, such as Orion's PR keep-up, whose prompt is a long brief), an unpaired reader and Hub get the prompt and title cut to 80 characters. Pairing guards the terminal and Resume.

The pairing key's reach grew with Resume: it used to mean "attach to a session that is already running"; now it also means "start an agent (`claude --resume` or `cursor-agent --resume`) in any folder the snapshot names". The folder always comes from the snapshot, never from the request, and headless runs are never resumed with one click. Issue #4199 tracks per-browser revocation of the key. Today that means every device on the tailnet, and every one of them is under Juniper's own login (checked 2026-12-02: 10 nodes, one login), plus Orion, which reads it on purpose. If a device that belongs to anyone else joins the tailnet, these three routes must move behind pairing first (issue #4199). The server enforces this at start: before it binds a non-loopback address it reads `tailscale status --json` and refuses to start when any peer belongs to another login, is shared in, or the list cannot be read. `--allow-foreign-peers` overrides. It checks once, at start; a device that joins later is caught at the next restart.

`cost_estimate_usd` is Claude Code's own list-price estimate. It is not a bill, and it has not been checked against real billing. A resumed, forked or compacted session starts from its parent's running total, so summing it across sessions counts the parent again: on 2026-12-02 at least $475.67 of a $4,723.90 sum was such double counting, in 5 sessions. Never sum it. The map says "includes the session it continues" on those sessions.

Per session, the snapshot holds:

- the first and last prompt Juniper typed, cut to 200 characters (text Claude Code injects, such as usage-limit notes, is filtered out);
- the folder it ran in (`cwd`), its git branch, its model, and the path of its transcript on athena;
- `cost_estimate_usd`: Claude Code's own list-price estimate for the session's tokens (`totalCostUSD`). It is not a bill and has not been checked against real billing. The map shows it as "est. $N (not a bill)";
- the files it edited, and the PR and issue numbers it touched.

It holds no tool output and no assistant text. Repo-wide counts (open issues, issues waiting on Juniper, open PRs) sit in `repo`, with the time they were fetched from GitHub. They are not Claude Prime's work; `prime` holds only Prime's status.

Cursor sessions come from `~/.cursor/projects/<slug>/agent-transcripts/<id>/<id>.jsonl`: the text inside `<user_query>` is the prompt (Cursor's injected "Briefly inform the user…" follow-ups are skipped), the first `<timestamp>` is the start, the file mtime is the last activity, edits come from `StrReplace`/`Write`-like tool calls, and PRs from PR links and `gh pr <verb> N` commands. Cursor writes no model name, so the model reads "unknown". Chat names come from `~/.cursor/chats/*/<id>/store.db`.

The transcript format is Claude Code's internal format, not a published contract. The parser counts lines it cannot read and shows that count in the page header.

## Handoffs, tangents and the Prime seat (Patch 2 + 3)

Long sessions fill their context and drop ideas on the way. This part makes a session hand its work to a fresh session before that happens, and keeps the ideas it did not build on the map until someone deals with them. Design: the "Patch 2 + 3" section of the spec.

**The control plane.** A second small server, `orion/dev_universe/control/server.py`, on 127.0.0.1:8791 only. It starts successor sessions, types messages into cc-* tmux panes, records handoffs and tangents, raises flags, and serves Prime's digest. Everything it does is one line in the coordination log, `~/.orion/dev-universe/log.jsonl` (mode 600, append-only). Edits go to their own file, `edits.jsonl`, which moves to `edits.jsonl.1` past 5 MB (one old file kept). Each 15 s check reads only the new lines of both files. Every write needs a token from `~/.orion/dev-universe/control.token` (Juniper and her sessions) or `prime.token` (the Prime seat, which cannot use `execute`). Every request must carry a loopback Host for port 8791. It starts sessions only in the main checkout or an Orion-Sapienform worktree. Nothing in it merges, pushes or closes a PR.

**Install.** `orion/dev_universe/systemd/install.sh` installs and restarts both user units: `orion-dev-universe` (the map, :8790) and `orion-dev-universe-control` (the control plane, :8791). Run it from the primary main checkout after merge. `--check` says what runs and changes nothing. Both end by asking the control plane `GET /health`; if it does not answer, they say so and exit 1. Logs: `journalctl --user -u orion-dev-universe-control`.

**The command.** A session talks to the control plane with `scripts/universe`. It is not called `du`, because `du` is the disk-usage command. Run it from your worktree root; it does not change folder, because `handoff new` writes the folder you are in into the page, and the successor starts there.

```bash
scripts/universe handoff new                       # prints the path of a prefilled page
scripts/universe handoff submit <page path>        # checks the page, starts the successor
scripts/universe handoff stop                     # kills this session's stuck successor and turns the note back on
scripts/universe tangent resolve <id> --built <PR> | --filed <issue> | --killed "<reason>"
scripts/universe blocked "<reason>"                # tells Prime this session is stuck
scripts/universe scope "<new scope>"               # tells Prime this session changed what it is doing
scripts/universe log message --to <session> "<text>"   # records a SendMessage you sent
scripts/universe find "<PR number or words>"        # which live session owns that work now
scripts/universe tell "<PR number or words>" "<text>"  # type one line to that session; "prime" is the Prime seat
scripts/universe digest [--since N] [--mark-read]  # what changed since Prime last read
scripts/universe prime start                       # starts the one Prime seat
```

If the control plane is not running, every command prints one line and exits 2: `control plane not running: install with orion/dev_universe/systemd/install.sh` (a submit adds where your page is saved).

**Finding and telling one session.** "Prime" here is the Claude Prime seat, a supervising Claude session. It is not Orion's Prime slow loop. Juniper tells it "PR 5769 merged, awaiting deploy". Prime runs `tell`, and one session hears it. `find` (`control/find.py`) uses the map and no model. The owner of a PR is the session that touched it last (`pr_touched` in the snapshot; the copy that Claude Code writes again at almost every turn does not count). If that session handed off after the touch, the owner is where its handoffs lead. A session and its successor are both named when both touched the PR within two hours, or when the first kept working after its handoff and later than its successor. When a session that touched the PR earlier still runs, or its successor does, and it did not hand the PR to the last one, all are named, at any distance in time, because the last may be a window that only helped with a conflict or a merge. So a window that once linked a PR keeps `tell` asking about that PR until it is closed. Asking costs one more command; a wrong send costs more. When two PRs are named and either may have more than one owner, it asks. Headless review runs own nothing. Words match a session's name, folder and PR titles, and next to a PR number they only narrow the owners down.

`tell` sends only when there is exactly one session and no doubt. It sends nothing and prints the candidates when the last session to touch the PR has ended, has no `cc-*` tmux pane or is the caller, when the words do not fit the owner, when the map is old and no new one came, or when the PR links in the map cannot be trusted (a search by words uses them too). The first name on a line is an exact address, and it always means that session.

`evals/run_find_eval.py` checks this against GitHub. It needs the transcripts on athena, so CI cannot run it and nothing runs it by itself: run it there after a change to `control/find.py`, `snapshot.py` or `links_ok`, and after a Claude Code update, and put the output in the pull request. How it works: it looks for the session whose tool call made the PR's last commit. On 2026-12-24, of the 60 newest PRs, 51 named that session or one its handoffs lead to, 0 named another, and 9 asked. The eval also counts the link rows that count as a touch (0.104 of 12,992 that day; the total grows by the hour). Claude Code's transcript format is not a contract. If a new version writes its copies elsewhere, that share jumps. `tell` judges the newest 100 link rows, and above 0.4 it asks instead of sending. In three weeks of real rows that share never passed 0.257, and a changed format would have been caught after about 2 hours, 10 at most. It also asks when there are fewer than 100 rows, when none of the newest rows is a touch, when a session worked 4 hours or more after the start of the hour of the newest row, and when the control plane runs code from before this check. The eval fails when more than 5% go wrong, and also when fewer than 70% of the PRs get one name that can be checked. A PR that no session is known to have touched always asks.

The map is rebuilt when a session starts or ends, which can be an hour apart. So `find` and `tell` first ask for a rebuild (the `poke` file) when the map is older than two minutes, and wait up to 90 seconds. If no new map comes, `tell` asks. An exact address does not wait. The same words from the same sender to the same session within ten minutes are sent once, also across a restart: the guard is read back from `log.jsonl`. A `tell` takes at most 700 characters, because Claude Code folds text over about 800. The box then shows only a mark, so nobody can check the words before Enter, and the session gets them marked as pasted, which it may not take for the sender's own. Longer messages on other routes did arrive whole in the real windows, checked in the transcript afterwards. Words arrive in their order, but line breaks and runs of spaces become one space.

A `tell` that asks (none, several, or a doubt) leaves a `tell_asked` line in `log.jsonl`: the words, the reason and the candidates. So how often it asks can be counted, and which send came after. The record of a `tell` that sent is its `message_delivered` line in `log.jsonl`: who sent it, to whom, the command id and the whole text. It shows what was typed. Only the Claude Prime seat's token can act as `prime`; any other token is refused. That stops a mistake, not a lie: every local session runs as the same user and can read both token files (mode 0600), and so can root in a container that holds the docker socket. So it does not prove that Juniper said the words. Her own words are in the Claude Prime seat's transcript.

**Typing is guarded** (`type_into` in `control/server.py`), for `tell`, handoff requests and flag pings alike. The pane is redrawn (a one-row resize and back, so an open window flickers once). Nothing is typed when the session shows a dialog, its input box holds a draft, or it is in shell mode, and the sender is told why. After typing, and before Enter, the box must hold exactly what was typed. If a person typed at the same moment, nothing is sent and their words stay. Then the box must become empty, which proves that it was sent. When that cannot be told, the answer is `UNCLEAR`, and a retry does not type it again. Checked 2026-12-24 on real Claude Code 2.1.357 windows of 80 and 92 columns, with messages of 20 to 3,500 characters. The box's drawing is read off the screen, so a new Claude Code version can break this; it then refuses and types nothing. A parked tangent no longer wakes Prime; it waits in the digest.

Who is acting: inside Claude Code the command reads `CLAUDE_CODE_SESSION_ID` and acts as that session. In a plain shell, Juniper adds `--actor juniper`. In the Prime seat it acts as Prime.

**The handoff, in order.**

1. The budget hook (`scripts/hooks/dev_universe_budget.py`) counts your typed prompts and context use. It runs when you submit a prompt, and after every tool call so that long work between prompts is checked too. After a tool call it looks at context only, and a subagent's calls are skipped. Text the control plane typed (a `[from ...]` message, a `[flag ...]` ping, a first prompt) does not count. Past the budget it adds a note to your turn: finish the step you are on, then hand off. It never blocks a prompt. After the first note it repeats at most every second prompt, or between tool calls each time the context has moved by 20,000 tokens. Once your handoff succeeded it stops. A handoff is refused when the target worktree's branch predates this feature (merge main first), or when your earlier successor still runs. `scripts/universe handoff stop` kills that stuck successor and turns the note back on. If the follow-up was already killed by hand, the same command still clears the star and turns the note back on. It says the note will show again only when that marker was actually removed. A stop that cannot kill every live follow-up leaves the marker and the star as they were, and the command prints which follow-ups it stopped and which ones are still up. When a follow-up never finished starting, the command says there is nothing to resume. The refusal also shows on your session's star on the map, with the reason, until the next handoff succeeds or the successor is stopped. The reason does not claim the follow-up is still running; it tells you how to check and how to clear it.
2. The budget depends on the work, read from the files the session edited: mostly `docs/*.md` is design (4 prompts), code or config is build (7), no edits yet is unknown (5), the Prime seat is 10. Context at 250,000 tokens also triggers it (`CONTEXT_LIMIT_TOKENS` in `control/budget.py`). Context is the last turn's input tokens. The limit is a token count because a working session compacts at about 367,000 tokens, long before 60% of a guessed 1,000,000 window (issue #5229). A session over 200,000 tokens that sits idle for about 54 minutes also compacts, so one that waits that long between 200,000 and 250,000 compacts with no context note. That is common: a session waiting on Juniper does it. `evals/run_handoff_eval.py --compactions-since <time> --list` counts the ones that lost a handoff this way (`missed_idle`), each judged by the limit in its own checkout. The hook reads the limit from the checkout the session started in, so an older worktree keeps its old limit until its branch merges main, and so do the sessions it hands off to. Once the context trigger fires it stays fired for that session, even after a compaction. If the check raises an error (a tool response over 32 MB, say), the hook stays quiet in the session and adds one line to `~/.orion/dev-universe/budget/hook_errors.log`, and past 1 MB that file moves to `hook_errors.log.1`. A `LookupError` line means three replies in a row carried no token counts, so the context check is blind for that session. Two cases leave no line: a transcript it cannot open, and Claude Code stopping the hook at its 5 second limit.
3. The session runs `scripts/universe handoff new` and fills the page: Doing, Done (with evidence), Open, Suggested but not done, Read first. The page lists the lineage's open tangents, so the session can agree with one instead of writing a copy.
4. `scripts/universe handoff submit <path>` sends it. A page missing a section, or with a tangent line that does not parse, is refused with the reason, and nothing starts.
5. The control plane writes the new tangent ids into the page and starts the successor: a plain `claude` in a new cc-* tmux server in the same worktree. Its first prompt is short and points to the page on disk. About 2 s later the control plane checks the successor still runs. If it already exited, the submit fails with the reason, nothing is parked, and the page is put back as written. A page hands off only once.
6. The successor's SessionStart hook logs `session_bound`. The map then draws the successor in its predecessor's galaxy, and the session panel's data carries `handoff_from`.
7. The old session is not killed. Its pane says the handoff happened. Juniper closes it.

**Tangent lines.** Under "Suggested but not done", one idea per line:

```markdown
- new: Retry the Hub tab on 502 — transcript:<session>#<message uuid>
- t-3f9a1c: Retry the Hub tab on 502      (agrees with an open tangent, by id only)
  - sub: Show "warming up" instead of an error   (a smaller idea under the line above)
```

On the map a tangent is an amber body. It has an amber thread to every galaxy that parked it. Its sub-ideas are small amber bodies orbiting it. A tangent three or more sessions parked is drawn larger. Its panel shows the idea, who parked it, its sub-ideas, where it came up, and the one command that takes it off the map.

**How a tangent leaves.** Only by a resolve: `--built <PR>` (a PR built it), `--filed <issue>` (an issue now holds it), or `--killed "<reason>"` (dropped, with a reason; an empty reason is refused). Prime can use `--built` and `--filed`. `--killed` needs Juniper or a session. When a parent is resolved, its open sub-ideas stay on the map.

**The Prime seat.** One supervising Claude session, started with `scripts/universe prime start` in the main checkout, in a cc-prime-* tmux. Its role is to observe, propose and coordinate. It never merges. It reads `scripts/universe digest`: handoffs, new and resolved tangents, open flags, live sessions and blocked sessions since its last read. No model makes the digest; it is counted from the log. Only Prime's own read moves its place in the log (`--mark-read` moves it for anyone else). The control plane checks every 15 s and raises a flag once per cause: two live sessions edited the same file within 60 s (`same_file`), a session said it is blocked, a session changed scope, a handoff parked a new tangent, a spawned session ran no turn within 60 s (`spawn_unbound`, often a trust prompt), or the edit log rotated twice between checks and lost lines (`edit_gap`). A predecessor and its successor are one line of work, so they never raise `same_file`; the same file and pair is flagged again after 10 minutes. It types one line into Prime's pane, at most once a minute: `[flag same_file] run: scripts/universe digest`.

**Flags and switches.**

- Turn the whole handoff nudge off: create the file `~/.orion/dev-universe/handoff.off`. Delete it to turn the nudge back on. This is the kill switch.
- Turn it off for one session: start it with `ORION_DEV_UNIVERSE_HANDOFF=0`.
- `DEV_UNIVERSE_CONTEXT_WINDOW=<tokens>` overrides the context window guess. The guess only sets the context share recorded with a handoff; it does not move the 250,000 limit.
- Headless runs (`claude -p`) are never nudged.
- Only a session in a managed cc-* tmux is nudged: `TMUX` is set and its socket's file name matches `^cc-[A-Za-z0-9_-]+$`. Juniper's wrapped sessions, Resume, successors and the Prime seat all run that way.
- No nudge when the control plane does not answer `GET /health` within 0.3 s.
- Before install there is no `~/.orion/dev-universe/control.token`, so both hooks (budget and edit log) do nothing. The kill switches above turn off the edit log too.

**What the map reads.** The snapshot reads the coordination log from its own state folder. It stays schema `orion.dev_universe.snapshot.v1`; it only adds keys: `handoff_from` on a session, `handoff_refused` (the reason, only while that refusal is still current), bodies of kind `tangent`, and `sources.coordination_log` (events read, lines that did not parse). The header shows that count. The map server also passes on three reads of the control plane: `/control/tangents`, `/control/digest` and `/control/events`. They are GETs only; nothing on the map can start a session, type into one, or resolve a tangent. They need the pairing cookie, like `/term`, because the digest and events carry session ids, blocked reasons and logged message text. An unpaired request gets 401 JSON. When the control plane is down they answer 503 with the reason. Every handoff records its kind, prompts and context share, and where those came from (`facts_source`: the predecessor's transcript, else the hook's state file). `orion/dev_universe/evals/run_handoff_eval.py` prints them with how many prompts each successor needed before its first edit. Hub has no route to the control plane at all (a test in `services/orion-hub/tests/test_dev_sessions_hub_tab.py` keeps it that way).

**UNVERIFIED.** None of this has run live yet. Not proven: a real successor binding through its SessionStart hook, the successor showing up in its predecessor's galaxy within 10 s, Prime pings landing in a real pane, and whether a fresh worktree makes `claude` ask to trust the folder before its hooks run. The live smoke below checks the first two.

## Checks

```bash
PYTHONPATH=. python -m pytest -q orion/dev_universe/tests
node --test orion/dev_universe/static/universe-core.test.js
node --test orion/dev_universe/static/*.test.js   # both page helpers at once
node --test orion/dev_universe/static/sessions-core.test.js
PUPPETEER_MODULE=services/orion-hub/node_modules/puppeteer \
  node orion/dev_universe/evals/sessions_browser_smoke.cjs http://127.0.0.1:8790 "$(cat ~/.orion/dev-universe/key)" /tmp   # needs serve.py running; never clicks Resume
PYTHONPATH=. python orion/dev_universe/evals/run_snapshot_eval.py            # live, host only
PYTHONPATH=. python orion/dev_universe/evals/run_handoff_eval.py             # read-only: rework after each handoff
PUPPETEER_MODULE=services/orion-hub/node_modules/puppeteer \
  node orion/dev_universe/evals/universe_browser_smoke.cjs http://127.0.0.1:8790 /tmp   # needs serve.py running
node orion/dev_universe/evals/terminal_browser_smoke.cjs http://<host>:8790 "$(cat ~/.orion/dev-universe/key)" <live-session-id> /tmp   # a live cc-* session
PYTHONPATH=. python orion/dev_universe/evals/terminal_loopback_smoke.py   # own server + throwaway tmux on loopback: attach, input, key rotation, attach log
PYTHONPATH=. python orion/dev_universe/evals/handoff_live_smoke.py --yes   # real claude in a scratch worktree: handoff, session_bound, galaxy join, tangent shows then leaves
```
