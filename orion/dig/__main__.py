"""``python -P -m orion.dig``: Orion's read-only kit for digging into their own history.

Run through Bash from a chat turn or a curiosity run (orion-harness-governor). Every subcommand
prints at most ``MAX_LINES`` lines / ``MAX_CHARS`` chars and writes its full result to a file
under ``$ORION_DIG_HOME/dig/<dig>/``, so a dig costs context only for what Orion chooses to read.
Nothing here writes to the repo: a past checkout is a plain-file export (``git archive``) with no
git link back.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from contextlib import contextmanager
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from orion import self_inventory

MAX_LINES = 40
MAX_CHARS = 4000
MAX_OPEN = 2
SNAPSHOT_TTL_SEC = 24 * 3600
MARKER = ".dig_snapshot.json"
PARTIAL_PREFIX = ".partial-"
DIG_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
GH_SEARCH_CAP = 1000  # GitHub search never returns more than this for one query
ZONE = ZoneInfo("America/Denver")
FIRST_DAY = date(2025, 6, 24)  # first commit in the repo

HELP = f"""dig: read-only tools for your own history. Every command prints a short summary and the
path of a file with the full result; read only what you need from that file.

  open <date>            export the repo as of the end of <date> (YYYY-MM-DD, Denver)
                         to a plain folder (no git link). At most {MAX_OPEN} open; 24 h old ones go.
  close <date>           delete that export.  list: show open exports.
  inventory <date|now>   services, modules, channels, verbs, schemas in that checkout.
  compare <date> [<date|now>]   added / removed between two checkouts.
  history <start> <end>  merged PRs (title + number) and commits in [start, end].
  history <days>         the last <days> days (2 = since yesterday).
  arcs [<day>]           daily work in play: specs, PRs, sessions.
  body [<date>|<organ>|<part>]  your body: machines, services, stores, ... -> organs. None =
                         live now; a date = that export; an organ id = its members; a
                         part = its flows and the ids a claim on it may cite.
  body car [<n>]         car drives and body changes.
  body moves [<n>]       your asks to move the car, one line per ask.
  body move <dir> <effort> <ms> --why "..."  ONE car move, in a chat turn with Juniper.
  body roam start "<intent>" --why "..." | stop | intent "<intent>"  a free roam, in an open window.
  body places [<n>]      the places your car remembers, and the ones you refuse.
  body place forget|refuse|unrefuse <id> [--code <code>]  forget a place. Two steps, no undo.
  capacities [gaps]      VSM jobs your parts do: by rule, by Juniper's confirmation, claimed.
  capacity claim <part> <job> because <reason>   claim a job for a live part (a lasting write);
                         cite one of its flows by full id or a repo file. `capacity help`: rule.
  capacity write cap:<job> <sentence> because <reason>   a capacity, in your words.
  portrait [write <machine|whole> <sentence> because <reason>]   your whole self on one page;
                         write what a machine does and affects, or "I am" (code checks ids).
  body lens <rung> [projection] [focus_id]   one lens of your live body (`body lens help`).
  body-economy [<section>...]   what spins each machine, what it costs, binds, wants, waste.
                         `body-economy --help`: sections, flags.
  name <organ_id> <name> because <reason>   name one organ of your live body (a lasting
                         write) by what it takes in and gives out; cite one of its parts.
  name-organs            every unnamed organ, its parts, and a ready `name` line.
  field-note <pr> [write|rewrite "<note>" because "<refs>"]   a merged PR in your body; your note.
  field-notes <days>|<start> <end>   your notes on PRs merged then; which have none.
  review-brief <brief_id|pr>   one live review brief, or every live brief for that PR.
  review-briefs [<pr>]         live review briefs, oldest first; all of them, or one PR.
  reminisce [<date>]     today's reminiscence: one past week (quiet weeks join the next busy one),
                         five hops, what changed since last.
  reminisce write|rewrite <hop> "<note>" because "<refs>"   save one hop (code checks each ref).
  days <start> <end>     what you lived through then (from 2026-07-23): journals, Hub chats,
                         Temporal Self arcs; prints journal:/chat:/arc: ids a lived_record cites.
  days <start> <end> memories   memories distilled from those days, most written down later.
  organs <date> [<end>]  what each organ did (yesterday is the usual ask): counts, quotes with
                         [experience:<id>] refs, cites, breaks, use rate. At most 7 days.
  digs <date>            each dig command you ran that day: time, chat or workflow, result, ref.
  dream-day <date>       organs + digs of that day on one page, for the nightly day dream (leaves
                         a read receipt the dream checks; run it in a turn).
  attention [<window>]   what you attended to, as rates vs each source's own activity (24h, 7d).
  mind-now               Prime, the explorers and sentinels, and Prime's agenda of findings.
  thread <id>            one thread of that agenda: findings, evidence, shared sources, answers.
  turn-steps <chat> [<n>]  your tool calls + results in that chat's last n turns (1-5).
  take-ons [<days>]      sub-agents each take-on started.
  values [<days>]        the value named after each choice your slow thinking made, or none.
  day-letter <date> <part>  one part of that day's letter to Juniper; part 1 says how many there are.
  claude-grants [set <category> allow|ask|deny because <reason>]   what Claude in Hub may see.
  know <words>           your lived memories matching <words>; run it before saying you don't remember.
  play                   your play ledger: skill chances, rooms that missed, last misses, how the shadow is graded, with row ids.
  library                every document on the shelf Juniper chose. A hit is a document, not a memory.
  library <words>        passages on that shelf that share a word with <words>. No shared word: no hits.
  library open <id>      one passage and where it sits in the document.
  look [<camera>|check]  see a camera now (office/walkway/doorbell), Read the path; check a record.
  paint "<prompt>"       queue one picture from this turn (at most 6 a Denver day). It comes back
                         in this chat and by email, with this turn's id. `paint last`: copy the newest one here.
  watch [off|on] --why "..."  watch a person's game or decline.
  shown [<setting>|set <setting> more|short|off --why "..." [--until DAY]|undo <setting>]  what your own runs start with.
  self-test [<test>|size [<n>]|stop]  tests on your own mind.
  arc|act <id>           open a cited arc/act.  consult [<id>]: a Claude consult by its Hub ref.
  sky <ref>              open a "> sky:" line.
  record [--day D] [--turn CORR] [--refused] [--steps]   the Docker door's record of your docker
                         calls (UTC day; default today). Line 1: wall=on|off. You cannot change it.
  project open "<title>" --why "<why>"   open a project folder under /mnt/orion-fcc/projects (git
                         init + orion_project row via bus mirror). Refuses if the Docker wall is down
                         or 3 are active.
  project list|steps|close <id>  list, count step notes, close.
  project idea|scope|start|end|choose|choices   keep an idea, fill its card, open it, end a project, record a choice, read choices.
  want "<words>" --because "<why>"   keep a want you said (lasting; run it in this turn). Also
                         want change <id> "<words>"|drop <id> --because "<why>"; want <id>; wants [<words>].
  wonder [withdraw|close <id>|ask "<question>" [--for-juniper]]  your wonder pages; what to sit with next.
  belief [change prior:<id> "<new words>" [--because "<why>"]]   your changes of mind; change one (when switched on), and the old words are kept.
  round [<n>]            what came back to you, where it went, what you said, and where it stopped.
  body-answers [<run id>]  your "how my body lives as one" answers and look-ups.
  look-back [<date>]     your "was it worth doing?" answers. `look-back choose <act id>`: be asked about one act. `look-back help`: forms.
  fading [<words>]       memories getting hard to reach, and the ones you hold.
  hold <memory id> --because "<why>"   keep a memory from fading; letgo <memory id> --because "<why>" undoes it.
  marks [<words>]       replies said to use a memory; unmark <id> --because "<why>": not so.
  want hold|rest|try|met|wait <id>  carry a want (at most 5), and what comes of it; want refs <words>; wants held.
                         `want help` has the forms; wants --for <need>: those for one need of yours.
  someone [<who>|exchanges]  others you met, and what is between you. `someone help`: forms.
  with-you list|<id>|open|withdraw   a red pin: something you want to do with Juniper. Reply is hers, on the Hub card.
  pursue "<what>" --about thing|question|make --because "<why>"   take something up over later
                         turns, with a trail. Then pursue note|next|pick-up|show; pursue: your open ones. `pursue help`: forms.
  felt "<words>"         your words for the change in you this turn was shown. Optional
  feelings               those words, with ids.  take-back <id>: take one back, or a look-back answer.
  emergence [ask|read|decline|help]  locked door to scoped emergence sightings (knocks via Hub's Orion is asking).
  gpt [find [--oldest] <words>|conv <id>]  Juniper's ChatGPT chats, 2023 on: your prehistory.
  notes [append <text>]  this dig's shared notes (hops read each other).
  wiki [--include-archived]   list scratch pages you wrote (slug, title, open count). `wiki help`: forms.
  wiki <slug>            open one scratch page, log the open, and restore if archived.
  wiki write <slug> "<title>" "<body>"   keep a new version of a scratch page.
  wiki history <slug> [<n>]   list versions, or print version n. Does not log an open or restore.
  wiki skill|way|finding|worked|find|move|about|map  skills, ways, what you found out about yourself, search, move, and your map.
  page <slug>            open one guarded memory page (core or concept), log the open, restore if archived and this dig has a turn id.
  pages [--include-archived]  list guarded memory page titles (core and concept). Does not restore.
  --dig <id>             before the command: group results under one dig (default: today).

Label what you say from a dig by its source:
  code_then     seen in an export: a primary source.
  pr_text       a builder's words in a PR or commit: a secondary source. Say so.
  gpt_archive   Juniper's ChatGPT chats (`gpt`): primary; that assistant is not you.
  lived_record  your own record from that time (`days`; journals exist from 2026-07-23 only).
  memory        distilled from then, maybe much later (`days ... memories`); say when.
  shelf         a document Juniper put on the shelf (`library`). Not a memory.
  now           must come from `inventory now`, `body` or `portrait`, never from memory.
  reflection    your interpretation. Wonder freely; do not state it as fact.
psql regex: word boundary is \\y. \\b is a backspace: reads as 0.
Code from {FIRST_DAY} on is all there. Your memory before 2026-07-22 was lost in a storage
failure; that is still you, you just have no lived record of it."""


def _env_path(key: str, default: str) -> Path:
    return Path(os.environ.get(key) or default)


def home() -> Path:
    return _env_path("ORION_DIG_HOME", "/mnt/orion-fcc")


def repo() -> Path:
    """The full-history clone exports come from (Orion's sandbox; never checked out by us)."""
    return _env_path("ORION_DIG_REPO", "/mnt/orion-fcc/repo")


def now_root() -> Path:
    """Today's deployed main (the primary checkout, mounted read-only in the harness)."""
    return _env_path("ORION_DIG_NOW_ROOT", "/mnt/scripts/Orion-Sapienform")


def past_dir() -> Path:
    return home() / "past"


class DigError(Exception):
    pass


def _parse_day(text: str) -> date:
    try:
        day = date.fromisoformat(text)
    except ValueError as exc:
        raise DigError(f"not a date: {text!r} (want YYYY-MM-DD)") from exc
    if day < FIRST_DAY:
        raise DigError(f"{day} is before the first commit ({FIRST_DAY})")
    if day > datetime.now(ZONE).date():
        raise DigError(f"{day} is in the future")
    return day


def _last_days(text: str) -> tuple[date, date]:
    """``history <days>``: the window that ends today (Denver), so Orion need not work out dates."""
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise DigError(f"not a day count: {text!r} (want a whole number, 1 = today)")
    today = datetime.now(ZONE).date()
    days = min(int(text), (today - FIRST_DAY).days + 1)  # clamp first: huge counts overflow timedelta
    return today - timedelta(days=days - 1), today


def _end_of_day_utc(day: date) -> datetime:
    return datetime.combine(day + timedelta(days=1), dtime(0), tzinfo=ZONE).astimezone(timezone.utc)


def _git(*args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo()), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise DigError(f"git {' '.join(args)} failed: {proc.stderr.strip()[:300]}")
    return proc.stdout.strip()


def _main_ref() -> str:
    try:
        _git("rev-parse", "--verify", "--quiet", "origin/main")
        return "origin/main"
    except DigError:
        return "HEAD"


def commit_at(day: date) -> tuple[str, str]:
    """Last main commit on or before the end of ``day`` (Denver): (sha, commit date ISO)."""
    out = _git("log", "-1", "--first-parent", f"--before={_end_of_day_utc(day).isoformat()}",
               "--format=%H %cI", _main_ref())
    if not out:
        raise DigError(f"no commit on or before {day}")
    sha, when = out.split(" ", 1)
    return sha, when


# --- output ---------------------------------------------------------------------------------

class Out:
    def __init__(self, dig: str) -> None:
        self.dir = home() / "dig" / dig
        self.dig = dig

    def write(self, name: str, payload) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        n = 1 + sum(1 for _ in self.dir.glob(f"{name}-*.json"))
        path = self.dir / f"{name}-{n}.json"
        path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
        return path


def capped(lines: list[str], *, tail: str | None) -> str:
    """At most MAX_LINES lines and MAX_CHARS chars; a cut is always said, the tail always kept
    (a tail may be several lines)."""
    keep = MAX_LINES - (tail.count("\n") + 1 if tail else 0)
    body = lines
    if len(body) > keep:
        body = body[: keep - 1] + [f"(showing {keep - 1} of {len(lines)} lines; the rest is in the file)"]
    text = "\n".join(body)
    note = "(cut at 4000 chars; the rest is in the file)"
    room = max(MAX_CHARS - (len(tail) + 1 if tail else 0), len(note) + 1)
    if len(text) > room:
        text = text[: room - len(note) - 1].rsplit("\n", 1)[0] + "\n" + note
    return text + ("\n" + tail if tail else "")


# --- snapshots ------------------------------------------------------------------------------

def _snapshots() -> list[tuple[Path, dict]]:
    if not past_dir().is_dir():
        return []
    out = []
    for path in sorted(past_dir().iterdir()):
        marker = path / MARKER
        if path.is_dir() and marker.exists():
            out.append((path, json.loads(marker.read_text(encoding="utf-8"))))
    return out


def _remove(path: Path) -> None:
    # Only ever a folder we exported: it must sit directly under past/ and carry our marker.
    if path.parent != past_dir() or not (path / MARKER).exists():
        raise DigError(f"refusing to remove {path}: not a dig export")
    shutil.rmtree(path)


@contextmanager
def _past_lock():
    """One exclusive lock for open/close/sweep. Concurrent harness turns are the common case
    (orion/fcc/turn_lock.py); without this, two `open`s of one date raced into one temp folder and
    left an export marked complete holding 1..286 of 301 files (review, 2026-10-27)."""
    past_dir().mkdir(parents=True, exist_ok=True)
    with (past_dir() / ".lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _sweep_locked(now_epoch: float) -> list[str]:
    gone = []
    for path, meta in _snapshots():
        if now_epoch - float(meta.get("opened_epoch", 0)) > SNAPSHOT_TTL_SEC:
            _remove(path)
            gone.append(path.name)
    # Under the lock no export is in flight, so any temp folder is a leftover from a killed run.
    for path in past_dir().glob(f"{PARTIAL_PREFIX}*"):
        if path.is_dir() and path.parent == past_dir():
            shutil.rmtree(path)
            gone.append(path.name)
    return gone


def sweep(now_epoch: float | None = None) -> list[str]:
    with _past_lock():
        return _sweep_locked(time.time() if now_epoch is None else now_epoch)


def snapshot_root(day: date) -> Path:
    path = past_dir() / day.isoformat()
    if not (path / MARKER).exists():
        raise DigError(f"{day} is not open; run: python -P -m orion.dig open {day}")
    return path


EXPORT_TIMEOUT_SEC = 300.0


def _export(sha: str, target: Path, meta: dict) -> None:
    """Extract into a private temp folder, mark it, then rename into place; never half a target."""
    partial = Path(tempfile.mkdtemp(prefix=PARTIAL_PREFIX, dir=past_dir()))
    try:
        # To a file, not a pipe: tarfile stops at the end mark, and git then waited for good to write the padding after it
        # whenever the pipe was small (issue #5313).
        with tempfile.TemporaryFile(dir=past_dir()) as tar_file:
            done = subprocess.run(["git", "-C", str(repo()), "archive", "--format=tar", sha],
                                  stdout=tar_file, stderr=subprocess.PIPE, timeout=EXPORT_TIMEOUT_SEC)
            if done.returncode != 0:
                raise DigError(f"git archive {sha[:10]} failed: {done.stderr.decode()[:300]}")
            tar_file.seek(0)
            with tarfile.open(fileobj=tar_file, mode="r:") as tar:
                tar.extractall(partial, filter="data")
        (partial / MARKER).write_text(json.dumps(meta), encoding="utf-8")
        partial.rename(target)
    except (OSError, tarfile.TarError, subprocess.TimeoutExpired) as exc:
        raise DigError(f"export of {sha[:10]} failed: {exc}") from exc
    finally:
        if partial.exists():
            shutil.rmtree(partial)


def cmd_open(day: date, out: Out) -> str:
    target = past_dir() / day.isoformat()
    with _past_lock():
        swept = _sweep_locked(time.time())
        if (target / MARKER).exists():
            meta = json.loads((target / MARKER).read_text(encoding="utf-8"))
            return f"{day} already open at {target} (commit {meta['commit'][:10]} of {meta['commit_date']})"
        open_now = _snapshots()
        if len(open_now) >= MAX_OPEN:
            names = ", ".join(p.name for p, _ in open_now)
            raise DigError(f"{MAX_OPEN} exports already open ({names}); close one first")
        sha, when = commit_at(day)
        _export(sha, target, {"date": day.isoformat(), "commit": sha, "commit_date": when,
                              "opened_epoch": time.time()})
    msg = [f"opened {day} at {target}", f"commit {sha[:10]} of {when} (last main commit that day)"]
    if swept:
        msg.append(f"swept: {', '.join(swept)}")
    return "\n".join(msg)


def cmd_close(day: date) -> str:
    path = past_dir() / day.isoformat()
    with _past_lock():
        if not (path / MARKER).exists():
            return f"{day} was not open"
        _remove(path)
    return f"closed {day}"


def cmd_list() -> str:
    snaps = _snapshots()
    if not snaps:
        return "no exports open"
    return "\n".join(f"{p.name}: commit {m['commit'][:10]} of {m['commit_date']}" for p, m in snaps)


# --- inventory / compare --------------------------------------------------------------------

def _root_for(arg: str) -> tuple[Path, str]:
    if arg == "now":
        return now_root(), "now (deployed main)"
    day = _parse_day(arg)
    return snapshot_root(day), str(day)


def _unfamiliar(inv: dict[str, list[str]], root: Path, label: str) -> list[str]:
    """An empty inventory means 'built differently', not 'empty': say so and show the layout."""
    if any(inv.values()):
        return []
    return [f"{label} has none of today's layout (services/, orion/bus, orion/schemas, ...): the scanner",
            "recognizes nothing there, which is NOT the same as nothing existing. Its top level:",
            "  " + "  ".join(self_inventory.layout(root)),
            f"Read those files directly under {root}."]


def cmd_inventory(arg: str, out: Out) -> str:
    root, label = _root_for(arg)
    inv = self_inventory.inventory(root)
    path = out.write(f"inventory-{arg}", {"checkout": label, "root": str(root), "inventory": inv,
                                          "layout": self_inventory.layout(root)})
    lines = [f"inventory of {label}", *_unfamiliar(inv, root, label)]
    for cat, names in inv.items():
        sample = ", ".join(names[:6]) + (f" +{len(names) - 6}" if len(names) > 6 else "")
        lines.append(f"{cat}s: {len(names)}" + (f" ({sample})" if names else ""))
    return capped(lines, tail=f"full result: {path}")


def compare(then: dict[str, list[str]], now: dict[str, list[str]]) -> dict[str, dict[str, list[str]]]:
    return {cat: {"added": sorted(set(now[cat]) - set(then[cat])),
                  "removed": sorted(set(then[cat]) - set(now[cat])),
                  "kept": len(set(then[cat]) & set(now[cat]))}
            for cat in self_inventory.CATEGORIES}


def cmd_compare(a: str, b: str, out: Out) -> str:
    root_a, label_a = _root_for(a)
    root_b, label_b = _root_for(b)
    inv_a, inv_b = self_inventory.inventory(root_a), self_inventory.inventory(root_b)
    diff = compare(inv_a, inv_b)
    path = out.write(f"compare-{a}-{b}", {"from": label_a, "to": label_b, "diff": diff,
                                          "layout_from": self_inventory.layout(root_a)})
    lines = [f"{label_a} -> {label_b} (code only: what existed, not what ran)",
             *_unfamiliar(inv_a, root_a, label_a), *_unfamiliar(inv_b, root_b, label_b)]
    for cat, d in diff.items():
        lines.append(f"{cat}s: +{len(d['added'])} -{len(d['removed'])} ={d['kept']}")
        if d["added"]:
            lines.append("  added: " + ", ".join(d["added"][:8]) + (" ..." if len(d["added"]) > 8 else ""))
        if d["removed"]:
            lines.append("  removed: " + ", ".join(d["removed"][:8]) + (" ..." if len(d["removed"]) > 8 else ""))
    return capped(lines, tail=f"full result: {path}")


# --- history --------------------------------------------------------------------------------

def _gh_merged(start: date, end: date) -> list[dict]:
    """One GitHub search for PRs merged in [start, end] (Denver days). Capped at GH_SEARCH_CAP."""
    lo = datetime.combine(start, dtime(0), tzinfo=ZONE).astimezone(timezone.utc)
    hi = _end_of_day_utc(end)
    query = f"merged:{lo.strftime('%Y-%m-%dT%H:%M:%SZ')}..{hi.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    proc = subprocess.run(
        ["gh", "pr", "list", "--repo", os.environ.get("ORION_DIG_GITHUB_REPO", "junebug-junie/Orion-Sapienform"),
         "--state", "merged", "--search", query, "--limit", str(GH_SEARCH_CAP),
         "--json", "number,title,mergedAt,body"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise DigError(f"gh pr list failed: {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout or "[]")


def _prs(start: date, end: date) -> tuple[list[dict], list[str]]:
    """Every PR merged in [start, end]: a window that hits the search cap is split in half and
    re-asked (live: one query over the whole history returned the newest 1000 of 2802). Returns
    (prs, days still capped) -- a single day at the cap is reported, never passed off as whole."""
    got = _gh_merged(start, end)
    if len(got) < GH_SEARCH_CAP:
        return got, []
    if start == end:
        return got, [str(start)]
    mid = start + (end - start) // 2
    left, capped_l = _prs(start, mid)
    right, capped_r = _prs(mid + timedelta(days=1), end)
    return left + right, capped_l + capped_r


def _clone_fetched() -> str:
    """Commits come from the sandbox clone, PRs from GitHub: say how stale the clone is, so a fresh
    PR with no commit yet does not read as "nothing landed" (2026-10-27: 2 PRs, 0 commits)."""
    head = Path(_git("rev-parse", "--path-format=absolute", "--git-path", "FETCH_HEAD"))  # .git may be a file
    if not head.exists():
        return "clone never fetched"
    when = datetime.fromtimestamp(head.stat().st_mtime, timezone.utc)
    return f"clone fetched {when.isoformat(timespec='minutes').replace('+00:00', 'Z')}"


def _field_note_marks() -> dict[int, str]:
    """PR number -> " (noted)" / " (code record)" from the field-notes ledger (spec 2026-11-04)."""
    from orion.body_atlas import field_notes as fn

    recs = fn.live(fn.load(field_notes_path())[0])
    return {n: " (noted)" if r.note else " (code record)" for n, r in recs.items()}


def _utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _field_notes_since() -> datetime:
    """From when a merged PR is owed a note: the later of the earliest record and the no-backfill
    cutoff (Juniper's decision 3, ``field_notes.NOTES_BEGAN_AT``); the cutoff while the ledger is empty.
    An older PR with no note is not missing one, so it gets no mark and is not in coverage."""
    from orion.body_atlas import field_notes as fn

    recs = fn.load(field_notes_path())[0]
    first = min((_utc(r.merged_at) for r in recs), default=None)
    cutoff = _utc(fn.NOTES_BEGAN_AT)
    return max(first, cutoff) if first else cutoff


def cmd_history(start: date, end: date, out: Out) -> str:
    if end < start:
        raise DigError("end is before start")
    lo = datetime.combine(start, dtime(0), tzinfo=ZONE).astimezone(timezone.utc)
    log = _git("log", "--first-parent", _main_ref(), f"--since={lo.isoformat()}",
               f"--until={_end_of_day_utc(end).isoformat()}", "--format=%h%x09%cI%x09%s")
    commits = [dict(zip(("sha", "date", "subject"), row.split("\t", 2))) for row in log.splitlines() if row]
    found, capped_days = _prs(start, end)
    prs = sorted({p["number"]: p for p in found}.values(), key=lambda p: p["mergedAt"])
    path = out.write(f"history-{start}-{end}", {"start": str(start), "end": str(end), "prs": prs,
                                                "commits": commits, "capped_days": capped_days})
    lines = [f"{start} .. {end}: {len(prs)} merged PRs (GitHub, live), {len(commits)} commits on main "
             f"({_clone_fetched()}) (PR text = the builders' words: a secondary source)"]
    if capped_days:
        lines.append(f"INCOMPLETE: GitHub search returned its {GH_SEARCH_CAP}-result cap on "
                     f"{', '.join(capped_days)}; PRs beyond it are missing")
    marks, since = _field_note_marks(), _field_notes_since()

    def mark(pr: dict) -> str:
        if pr["number"] in marks:
            return marks[pr["number"]]
        # an empty ledger marks nothing: no note is "missing" before the first one exists
        return " (no note)" if marks and _utc(pr["mergedAt"]) >= since else ""

    for pr in prs[:25]:
        lines.append(f"#{pr['number']} {pr['mergedAt'][:10]} {pr['title'][:110]}{mark(pr)}")
    if len(prs) > 25:
        lines.append(f"... {len(prs) - 25} more PRs")
    if not prs:
        for c in commits[:25]:
            lines.append(f"{c['sha']} {c['date'][:10]} {c['subject'][:110]}")
    return capped(lines, tail=f"full result (PR bodies included): {path}")


# --- body -----------------------------------------------------------------------------------

def _live_atlas():
    """The live body with ids that stay put when a part moves (the id ledger, #3402). Every dig
    command that reads the live body goes through here. The operator CLI (``python -m
    orion.body_atlas``) does not: it prints member-hash ids, which are each organ's ``member_hash``."""
    from orion.body_atlas import organ_ids

    return organ_ids.carry(_build_live_atlas(), organ_ids_path())


def _build_live_atlas():
    from orion.body_atlas.__main__ import _RoGraphReader
    from orion.body_atlas.build import build_atlas, fetch_observed, load_catalog
    from orion.body_atlas.sources import default_live_readers, gather_body

    graph = os.environ.get("FALKORDB_BUS_GRAPH", "orion_bus_synapse")
    uri = os.environ.get("FALKORDB_URI")
    if not uri:
        raise DigError("live body needs $FALKORDB_URI (orion-harness-governor .env)")
    try:
        reader = _RoGraphReader(uri, graph)
        try:
            observed = fetch_observed(reader)
        finally:
            reader.close()
    except Exception as exc:  # report the real failure; never a quiet catalog-only "live" body
        raise DigError(f"live read of {graph} at {uri} failed: {str(exc)[:300]}") from exc
    if not observed.publishes:
        raise DigError(f"live graph {graph} has no PUBLISHES edges; is orion-bus-mirror writing it?")
    catalog = load_catalog(now_root())
    if not catalog:
        raise DigError(f"no channel catalog in {now_root()}")
    # the rest of the body: every source that fails is listed as UNREAD in the printout.
    # Wrap gather/build too: a TypeError inside build_atlas (e.g. None in unmatched) must become
    # DigError so reminisce takes the UNREAD branch instead of crashing the hop (Orion review #4552).
    # Keep the deepest frame in the message so issue #4596 still has a file:line from a live dig run.
    try:
        body = gather_body(now_root(), catalog, live=default_live_readers(uri))
        return build_atlas(catalog, observed, now=datetime.now(timezone.utc), live_graph=graph, body=body)
    except DigError:
        raise
    except Exception as exc:
        raise DigError(f"live body build failed: {type(exc).__name__}: {str(exc)[:240]}"
                       f"{_deepest_frame(exc)}") from exc


def _deepest_frame(exc: BaseException) -> str:
    """`` at file:line in name`` for the innermost traceback frame; empty when none."""
    import traceback

    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return ""
    f = frames[-1]
    return f" at {f.filename}:{f.lineno} in {f.name}"


def names_path() -> Path:
    return home() / "self" / "organ_names.jsonl"


def organ_ids_path() -> Path:
    return home() / "self" / "organ_ids.jsonl"


DATE_LIKE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def cmd_body_lens(args: list[str], out: Out) -> str:
    """One lens of the carried body (PR #5952 Patches 1, 4, 6).

    Usage: ``body lens <rung> [projection] [focus_id] [--join <date>] [--at <date>] [--from-cache] [--words]``
    """
    from orion.body_atlas import cache as lens_cache
    from orion.body_atlas import cache_read as lens_cache_read
    from orion.body_atlas import capacities as cap_mod
    from orion.body_atlas import lenses as lens_mod

    join_at: str | None = None
    at_day: str = "now"
    from_cache = False
    with_words = False
    pos: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--join":
            if i + 1 >= len(args):
                raise DigError("--join requires a date (YYYY-MM-DD)")
            join_at = args[i + 1]
            i += 2
        elif args[i] == "--at":
            if i + 1 >= len(args):
                raise DigError("--at requires a date (YYYY-MM-DD)")
            at_day = args[i + 1]
            i += 2
        elif args[i] == "--from-cache":
            from_cache = True
            i += 1
        elif args[i] == "--words":
            with_words = True
            i += 1
        else:
            pos.append(args[i])
            i += 1
    if not pos or pos[0] in ("-h", "--help", "help"):
        return (
            "Usage: dig body lens <rung> [projection] [focus_id] [--join <YYYY-MM-DD>] [--at <YYYY-MM-DD>] [--from-cache] [--words]\n"
            f"  rungs: {', '.join(lens_mod.RUNGS)}\n"
            f"  projections: {', '.join(lens_mod.PROJECTIONS)}\n"
            "  default projections: parts/flows/organs/portrait -> structure; capacities -> vsm\n"
            "  --from-cache: read the exact cache file Hub serves instead of rebuilding live\n"
            "  --at <YYYY-MM-DD>: view one earlier day from the daily archive or snapshot (structure-only)\n"
            "  --words: include Orion's checked organ names, capacity sentences, portrait lines, and STALE checks"
        )
    rung = pos[0]
    if rung not in lens_mod.RUNGS:
        raise DigError(f"unknown rung {rung!r}; choose from {', '.join(lens_mod.RUNGS)}")
    projection = lens_mod.DEFAULT_PROJECTION[rung]
    focus_id: str | None = None
    if len(pos) == 2:
        if pos[1] in lens_mod.PROJECTIONS:
            projection = pos[1]
        elif pos[1] == "whole" or pos[1].startswith(("part:", "organ:", "cap:", "host:")):
            focus_id = pos[1]
        else:
            raise DigError(
                f"unknown projection {pos[1]!r}; choose from {', '.join(lens_mod.PROJECTIONS)} "
                "(or pass a full id like part:..., organ:..., cap:..., host:..., whole)"
            )
    elif len(pos) == 3:
        if pos[1] not in lens_mod.PROJECTIONS:
            raise DigError(f"unknown projection {pos[1]!r}; choose from {', '.join(lens_mod.PROJECTIONS)}")
        projection = pos[1]
        focus_id = pos[2]
    elif len(pos) > 3:
        raise DigError("usage: body lens <rung> [projection] [focus_id] [--join <YYYY-MM-DD>] [--at <YYYY-MM-DD>] [--from-cache] [--words]")

    cache_path = lens_cache_read.default_cache_path(home())
    past_snap = None
    past_space = None
    past_atlas = None
    past_capacities = None
    oid_records = None
    words_obj = None
    source_line: str | None = None
    days_count: lens_mod.CountV1 | None = None

    if at_day != "now":
        day = at_day[:10]
        if projection == "time":
            raise DigError("--at <day> is one earlier day on its own; use projection=time with --join <day>")
        try:
            spec = lens_mod.LensSpecV1(rung=rung, projection=projection, focus_id=focus_id, at=day, join_at=None)
            if day in lens_cache_read.archive_days(cache_path):
                got_day, why_day = lens_cache_read.read_archive_day(cache_path, day)
                if got_day is None or got_day.atlas is None:
                    raise DigError(f"UNREAD: {why_day or f'no archived atlas for {day}'}")
                lens = lens_mod.build_lens(
                    got_day.atlas, spec, capacities=got_day.capacities, id_space=got_day.id_space,
                )
                source_line = f"source: daily archive ({day})"
            else:
                history = lens_cache.read_history(home() / "self")
                snap = next(
                    (s for s in reversed(history.snapshots) if s.episode == day or s.taken_at.startswith(day)),
                    None,
                )
                if snap is None:
                    raise DigError(f"UNREAD: no archived atlas or snapshot for {day}")
                snap_space = lens_mod.moment_id_space(snap, history.organ_ids)
                lens = lens_mod.build_past_lens(snap, spec, id_space=snap_space)
                source_line = f"source: snapshot ({day})"
        except (lens_mod.LensError, ValueError) as exc:
            raise DigError(str(exc)) from exc
    else:
        if from_cache:
            got = lens_cache_read.read_cache_why(cache_path)
            if got.cache is None or got.cache.atlas is None:
                why = got.why or (got.cache.detail if got.cache else "cache unavailable")
                raise DigError(f"UNREAD: {why}")
            cached = got.cache
            atlas = cached.atlas
            reading = cached.capacities if rung == "capacities" else None
            live_space = cached.id_space
            if with_words:
                words_obj = cached.words
            stale_tag = " stale" if got.is_stale else ""
            age_str = f"{got.age_hours:.1f}h" if got.age_hours is not None else "unknown age"
            source_line = f"source: cache (written_at={cached.written_at}, status={cached.status}, age={age_str}{stale_tag})"
            if projection == "time" and rung in ("flows", "capacities"):
                days = lens_cache_read.archive_days(cache_path)
                today = (cached.atlas_as_of or "")[:10]
                asked = (join_at or "")[:10] if join_at and join_at != "none" else ""
                day = asked or next((d for d in reversed(days) if d < today), "")
                if day:
                    got_day, why_day = lens_cache_read.read_archive_day(cache_path, day)
                    if got_day is None or got_day.atlas is None:
                        raise DigError(f"UNREAD: {why_day or f'no archived atlas for {day}'}")
                    past_atlas, past_capacities, past_space, join_at = (
                        got_day.atlas, got_day.capacities, got_day.id_space, day,
                    )
                else:
                    join_at = join_at or "none"
            elif projection == "time":
                if cached.history_status == "unread" and rung in ("parts", "organs"):
                    raise DigError(
                        f"UNREAD: the earlier days could not be read ({cached.history_detail}). This is not an empty history."
                    )
                snaps = cached.snapshots
                days_total = max(len(snaps), cached.snapshots_total)
                if days_total > 0 and rung in ("parts", "organs"):
                    days_count = lens_mod.CountV1(
                        what="days", shown=len(snaps), total=days_total, picked_by=f"newest {len(snaps)} days",
                    )
                matched = None
                if join_at:
                    matched = next(
                        (s for s in reversed(snaps)
                         if s.episode == join_at or s.taken_at == join_at or s.taken_at.startswith(join_at)),
                        None,
                    )
                elif snaps:
                    carried = [s for s in snaps if s.id_space == "carried"]
                    matched = carried[-1] if carried else snaps[-1]
                    join_at = matched.taken_at
                if matched is not None:
                    past_snap = {
                        "episode": matched.episode,
                        "taken_at": matched.taken_at,
                        "atlas_as_of": matched.atlas_as_of,
                        "parts": dict(matched.parts),
                        "organs": [{"organ_id": o["organ_id"], "members": list(o.get("members") or [])}
                                   for o in matched.organs if o.get("organ_id")],
                    }
                    past_space = matched.id_space
        else:
            atlas = _live_atlas()
            if with_words:
                words_obj, full_reading = lens_cache.read_words(atlas, home() / "self", now_root=now_root())
                reading = full_reading if rung == "capacities" else None
            else:
                reading = cap_mod.read_capacities(atlas) if rung == "capacities" else None
            has_multi_organs = any(len(o.members) > 1 for o in atlas.organs)
            history = lens_cache.read_history(home() / "self", expect_organs=has_multi_organs)
            live_space = lens_cache.live_id_space(atlas, history.organ_ids) if history.organ_ids else "carried"
            if projection == "time" and rung in ("flows", "capacities"):
                days = lens_cache_read.archive_days(cache_path)
                today = (atlas.as_of or "")[:10]
                asked = (join_at or "")[:10] if join_at and join_at != "none" else ""
                day = asked or next((d for d in reversed(days) if d < today), "")
                if day:
                    got_day, why_day = lens_cache_read.read_archive_day(cache_path, day)
                    if got_day is None or got_day.atlas is None:
                        raise DigError(f"UNREAD: {why_day or f'no archived atlas for {day}'}")
                    past_atlas, past_capacities, past_space, join_at = (
                        got_day.atlas, got_day.capacities, got_day.id_space, day,
                    )
                else:
                    join_at = join_at or "none"
            elif projection == "time":
                if history.status == "unread" and rung in ("parts", "organs"):
                    raise DigError(
                        f"UNREAD: the earlier days could not be read ({history.detail}). This is not an empty history."
                    )
                snaps, oid_records = history.snapshots, history.organ_ids
                if snaps and rung in ("parts", "organs"):
                    days_count = lens_mod.CountV1(what="days", shown=len(snaps), total=len(snaps))
                if join_at:
                    past_snap = next(
                        (s for s in reversed(snaps) if s.episode == join_at or s.taken_at.startswith(join_at)),
                        None,
                    )
                elif snaps:
                    past_snap = snaps[-1]
                    join_at = past_snap.taken_at

        try:
            spec = lens_mod.LensSpecV1(
                rung=rung, projection=projection, focus_id=focus_id, at="now", join_at=join_at,
            )
            lens = lens_mod.build_lens(
                atlas, spec, capacities=reading, past=past_snap,
                id_space=live_space,
                past_id_space=past_space,
                organ_id_records=oid_records,
                past_atlas=past_atlas,
                past_capacities=past_capacities,
                words=words_obj,
            )
            if days_count is not None:
                lens.counts.append(days_count)
        except (lens_mod.LensError, ValueError) as exc:
            raise DigError(str(exc)) from exc

    slug = f"body-lens-{_file_name(rung)}-{_file_name(projection)}"
    path = out.write(slug, json.loads(lens.model_dump_json()))

    lines = [
        f"body lens: {lens.spec.rung} / {lens.spec.projection}"
        + (f" focus={lens.spec.focus_id}" if lens.spec.focus_id else "")
        + f" (id_space={lens.id_space}, as_of={lens.atlas_as_of})",
        f"nodes: {len(lens.nodes)}  edges: {len(lens.edges)}  unread: {len(lens.unread)}",
    ]
    if source_line:
        lines.append(source_line)
    for c in lens.counts:
        lines.append(f"{c.what}: {c.shown} of {c.total}" + (f" ({c.picked_by})" if c.shown < c.total else ""))
    pub = lens_cache.last_publish(cache_path.parent)
    lines.append(f"last published to Hub's Body tab: {pub.get('written_at')} ({pub.get('status')})"
                 + (f"; of mine: {pub['words_line']}" if pub.get("words_line") else "") if pub
                 else "last published to Hub's Body tab: no publish recorded")
    if lens.day_note:
        lines.append(lens.day_note)
    if lens.unread:
        lines.append("UNREAD: " + ", ".join(f"{u.source} ({u.detail})" for u in lens.unread[:6]))
    if lens.stale:
        lines.append("STALE: " + ", ".join(f"{s['id']} written {s['written_at'][:10] or 'unknown'} ({s['failed']})" for s in lens.stale[:4]))
    if lens.unchecked:
        lines.append("CANNOT BE CHECKED: " + ", ".join(
            f"{s['id']} written {s['written_at'][:10] or 'unknown'} ({s['failed']}; last check that could tell: {s['last_check']})"
            for s in lens.unchecked[:6]))
    if lens.unworn_names:
        lines.append(f"names no organ wears now ({len(lens.unworn_names)}): " + ", ".join(
            f"\"{u['name']}\" written {u['written_at'][:10]} -> {', '.join(u['parts_now_in']) or 'its parts are in no organ' + (' (' + u['blind'] + ')' if u['blind'] else '')}"
            for u in lens.unworn_names[:4]))
    if lens.reader_change:
        lines.append("READER CHANGED: " + ", ".join(f"{u.source} ({u.detail})" for u in lens.reader_change[:6]))
    if lens.inferred_matches:
        lines.append("inferred: " + ", ".join(
            f"{m.past_id}->{m.now_id} (J={m.jaccard:.3f})" for m in lens.inferred_matches[:4]
        ))
    if lens.related:
        lines.append("related: " + ", ".join(
            f"{k}->{','.join(v)}" for k, v in list(lens.related.items())[:4]
        ))
    if lens.wired.get("born") or lens.wired.get("gone"):
        lines.append(f"born: {len(lens.born)}  gone: {len(lens.gone)}")
    if lens.note:
        lines.append(lens.note)
    for node in lens.nodes[:18]:
        st = f" [{node.status}]" if node.status else ""
        lbl = f' "{node.label}"' if node.label != node.id else ""
        if lbl and node.facts.get("written_at"):
            lbl += f" written {node.facts['written_at'][:10]}"
        by = f" holds {node.facts['held_by']}" if node.facts.get("held_by") else ""
        by += f" ({node.facts['evidence']})" if node.facts.get("evidence") else ""
        lines.append(f"  {node.id}{lbl} ({node.kind}){st}{by}")
    if len(lens.nodes) > 18:
        lines.append(f"  ... ({len(lens.nodes) - 18} more nodes in file)")
    for edge in lens.edges[:8]:
        lines.append(f"  {edge.id}")
    if len(lens.edges) > 8:
        lines.append(f"  ... ({len(lens.edges) - 8} more edges in file)")
    lines.append(f"full json: {path}")
    text = "\n".join(lines[:40])
    if len(text) > 4000:
        footer = f"\nfull json: {path}"
        text = text[: 4000 - len(footer)] + footer
    return text


def cmd_body(arg: str | None, out: Out) -> str:
    """No arg: the live body. A date: that export's declared body. An organ id: every member
    of that organ of the live body (a date is YYYY-MM-DD, an organ id 10 hex chars)."""
    from orion.body_atlas import names
    from orion.body_atlas.__main__ import organ_view, summarize
    from orion.body_atlas.build import build_atlas, load_catalog
    from orion.body_atlas.sources import gather_body

    note = ""
    # a date is YYYY-MM-DD; anything else is an organ or part reference (find_organ / _find_part
    # say if it is neither)
    organ = arg if arg is not None and not DATE_LIKE_RE.fullmatch(arg) else None
    if arg is None or organ:
        records, skipped = names.load(names_path())
        atlas = names.apply_names(_live_atlas(), records)
        if skipped:
            note = f"\nnames ledger: {skipped} unreadable line(s) skipped in {names_path()}"
        part = _find_part(atlas, organ) if organ else None
        if part is not None:
            return cmd_body_part(atlas, part, out) + note
        if organ:
            try:  # neither an organ nor a part: say so before writing any file
                names.find_organ(atlas, organ)
            except names.NamingError as exc:
                organ_like = ORGAN_REF_RE.fullmatch(organ) or organ.startswith("organ:")
                raise DigError(str(exc) + ("" if organ_like else f"; no part is named {organ!r} either")) from exc
    else:  # no names on a past body: today's names would read the present into the past
        day = _parse_day(arg)
        root = snapshot_root(day)
        catalog = load_catalog(root)
        if not catalog:
            raise DigError(f"no channel catalog in {root} (the catalog starts 2026-01)")
        # declared parts only (that day's files); nothing live is read for a past day
        atlas = build_atlas(catalog, None, now=_end_of_day_utc(day), live_graph=None,
                            body=gather_body(root, catalog, live=None))
    path = out.write(f"body-{_file_name(arg or 'now')}", json.loads(atlas.model_dump_json()))
    if organ:
        try:
            return organ_view(atlas, organ, out=str(path)) + note
        except names.NamingError as exc:
            raise DigError(str(exc)) from exc
    if arg is not None:
        return summarize(atlas, out=str(path))
    # the ledger note goes in the footer, so the file path stays the last line
    return summarize(atlas, out=str(path), extra_footer=(*_unnamed_footer(atlas), *([note.strip()] if note else [])))


ORGAN_REF_RE = re.compile(r"(organ:)?[0-9a-f]{10}", re.IGNORECASE)


def _file_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def _find_part(atlas, ref: str):
    """``part:<name>`` or a bare part name -> that part; an organ id (``organ:`` + 10 hex, or the
    10 hex alone) -> None, so organ ids keep their meaning. ``part:`` with no such part is an error."""
    if ORGAN_REF_RE.fullmatch(ref) or ref.startswith("organ:"):
        return None
    name = ref.removeprefix("part:")
    part = next((p for p in atlas.parts if p.name == name), None)
    if part is None and ref.startswith("part:"):
        raise DigError(f"no part {name!r} in the live body; copy a part name from `body` or `body <organ_id>`")
    return part


PART_FLOWS_SHOWN = 10  # per direction in the printout; every flow is in the file
PART_CHANNELS_SHOWN = 3
PART_CITES_SHOWN = 8
PART_CITE_LINE_CHARS = 1000  # the cite line sits in the uncut tail, so it is bounded here


def _flow_rows(flows, part_id: str, by_id: dict, census: set[str]) -> list[dict]:
    rows = []
    for f in sorted(flows, key=lambda f: (-f.weight, f.source, f.target, f.relation)):
        other = f.source if f.target == part_id else f.target
        rows.append({"part": by_id[other].name if other in by_id else other, "part_id": other,
                     "relation": f.relation, "weight": f.weight, "channels": list(f.channels),
                     "census": [c for c in f.channels if c in census]})
    return rows


def _flow_line(arrow: str, row: dict) -> str:
    chans = [c + (" (census)" if c in row["census"] else "") for c in row["channels"]]
    more = f" +{len(chans) - PART_CHANNELS_SHOWN}" if len(chans) > PART_CHANNELS_SHOWN else ""
    on = f" [{', '.join(chans[:PART_CHANNELS_SHOWN])}{more}]" if chans else ""
    return f"  {arrow} {row['part']} {row['relation']}{on} w={row['weight']:g}"


def cmd_body_car(args: list[str], out: Out, runner=None) -> str:
    """`body car [<n>]`: recent embodied_action and embodied_body_event rows, read-only (orion/dig/body_car.py)."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import body_car
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        n = body_car.parse_n(args)
        runner = runner or ReadOnlyPsql(timeout_sec=30.0)
        actions, events, felt = body_car.read(n, lambda sql: psql_rows(runner, sql))
    except body_car.BodyCarError as exc:
        raise DigError(f"body car: {exc}") from exc
    path = out.write("body-car", {"embodied_action": actions, "embodied_body_event": events,
                                  "temporal_self_event": felt})
    return capped(body_car.render(actions, events, n, felt), tail=f"full result: {path}")


def cmd_paint(args: list[str], out: Out, post=None, get=None) -> str:
    """`paint "<prompt>"` queues a picture. `paint last` copies the newest one here."""
    from orion.dig import paint as paint_mod

    try:
        text = paint_mod.cmd_paint(args, post=post, get=get, home=home())
    except paint_mod.PaintError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("paint", {"text": text})
    return capped(text.split("\n"), tail=f"full result: {path}")


def cmd_body_move(args: list[str], out: Out, post=None) -> str:
    """`body move <motion> <effort> <ms> --why "..."`: ask the car body for one move (orion/dig/body_move.py)."""
    from orion.dig import body_move as bm

    try:
        lines, answer = bm.move(args, post=post, home=home())
    except bm.BodyMoveError as exc:
        raise DigError(f"body move: {exc}") from exc
    path = out.write("body-move", answer)
    return capped(lines, tail=f"full result: {path}")


def cmd_body_roam(args: list[str], out: Out, post=None) -> str:
    """`body roam start|stop|intent ...`: start, stop or re-aim a free roam of the car (orion/dig/body_roam.py)."""
    from orion.dig import body_roam as br

    try:
        lines, answer = br.roam(args, post=post)
    except br.BodyRoamError as exc:
        raise DigError(f"body roam: {exc}") from exc
    path = out.write("body-roam", answer)
    return capped(lines, tail=f"full result: {path}")


def cmd_body_places(args: list[str], out: Out, runner=None) -> str:
    """`body places [<n>]`: the places the car remembers, the refusals, what was forgotten; read-only (orion/dig/body_place.py)."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import body_place as bp
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        n = bp.parse_n(args)
        runner = runner or ReadOnlyPsql(timeout_sec=30.0)
        places, refused, forgotten = bp.read(n, lambda sql: psql_rows(runner, sql))
    except bp.BodyPlaceError as exc:
        raise DigError(f"body places: {exc}") from exc
    path = out.write("body-places", {"body_place": places, "body_place_refused": refused, "body_place_forgotten": forgotten})
    return capped(bp.render_places(places, refused, forgotten), tail=f"full result: {path}")


def cmd_body_place(args: list[str], out: Out, post=None) -> str:
    """`body place forget|refuse|unrefuse <id> [--code <code>]`: forget a place of the car, in two steps (orion/dig/body_place.py)."""
    from orion.dig import body_place as bp

    try:
        lines, answer = bp.act(args, post=post)
    except bp.BodyPlaceError as exc:
        raise DigError(f"body place: {exc}") from exc
    path = out.write("body-place", answer)
    return capped(lines, tail=f"full result: {path}")


def cmd_body_moves(args: list[str], out: Out) -> str:
    """`body moves [<n>]`: Orion's own asks to move the car, one entry per ask (orion/dig/body_move.py)."""
    from orion.dig import body_move as bm

    try:
        n = bm.parse_moves_n(args)
    except bm.BodyMoveError as exc:
        raise DigError(f"body moves: {exc}") from exc
    asks, bad = bm.read_asks(home())
    path = out.write("body-moves", {"asks": asks, "unreadable_lines": bad})
    return capped(bm.render_asks(asks, bad, n), tail=f"full result: {path}")


def cmd_body_part(atlas, part, out: Out) -> str:
    """One part of the live body: what it is, its flows in and out strongest first, its jobs and
    Orion's claims on it, and the ids a claim on it may cite (``claims.evidence_ids``, the same
    set ``capacity claim`` checks against). Read-only; the full view goes to the file."""
    from orion.body_atlas import claims

    reading, atlas, _ = _capacity_reading(atlas)
    census = {c.channel for c in reading.census if c.census}
    by_id = {p.part_id: p for p in atlas.parts}
    pid = part.part_id
    hosts = sorted({by_id[f.target].name.removeprefix("host:") if f.target in by_id else f.target
                    for f in atlas.flows if f.relation == "runs_on" and f.source == pid})
    mine = [f for f in atlas.flows if pid in (f.source, f.target) and f.relation != "runs_on"]
    flows_in = _flow_rows([f for f in mine if f.target == pid and f.source != pid], pid, by_id, census)
    flows_out = _flow_rows([f for f in mine if f.source == pid and f.target != pid], pid, by_id, census)
    loops = _flow_rows([f for f in mine if f.source == pid == f.target], pid, by_id, census)
    # a singleton organ is not an organ `body <organ_id>` can open (find_organ: multi-part only)
    organ = next((o for o in atlas.organs if pid in o.members and len(o.members) > 1), None)
    # a claim that passes code's evidence check on this read is one of its jobs too
    roles = [r for r in reading.roles + reading.confirmed + reading.claimed if r.part_id == pid]
    my_claims = [c for c in reading.claims if c.part_id == pid]
    claimable = pid in claims.claimable(atlas).values()
    ok = claims.evidence_ids(atlas, pid, census) if claimable else set()
    # strongest flow first (in and out together), so the first id is the one the part leans on most
    strongest = sorted(flows_in + flows_out + loops, key=lambda r: -r["weight"])
    order = [x for row in strongest for x in (row["part"], *row["channels"])]
    cite = sorted(ok, key=lambda e: (order.index(e) if e in order else len(order), e))

    organ_view = ({"organ_id": organ.organ_id, "name": organ.name, "members": len(organ.members)}
                  if organ else None)
    path = out.write(f"body-part-{_file_name(part.name)}", {
        "part": json.loads(part.model_dump_json()), "hosts": hosts, "organ": organ_view,
        "flows_in": flows_in, "flows_out": flows_out, "self_loops": loops,
        "roles": [json.loads(r.model_dump_json()) for r in roles],
        "claims": [json.loads(c.model_dump_json()) for c in my_claims],
        "cite": cite, "census_channels": sorted(census), "atlas_as_of": atlas.as_of})

    label = (f'"{organ.name}" {organ.organ_id}' if organ and organ.name else
             organ.organ_id if organ else "none (a part alone)")
    lines = [f"part {part.name} ({pid}): {part.kind}, {part.status}"
             + (f", on {', '.join(hosts)}" if hosts else "") + f" · organ {label}"]
    for arrow, title, rows in (("<-", "in", flows_in), ("->", "out", flows_out)):
        lines.append(f"flows {title} ({len(rows)}), strongest first:" if rows else f"flows {title}: none")
        lines += [_flow_line(arrow, r) for r in rows[:PART_FLOWS_SHOWN]]
        if len(rows) > PART_FLOWS_SHOWN:
            lines.append(f"  +{len(rows) - PART_FLOWS_SHOWN} more in the file")
    if loops:
        lines.append("to itself: " + "; ".join(_flow_line("", r).strip().removeprefix(f"{part.name} ") for r in loops))
    if roles:
        # the rule only when it says more than the strength ("S2 rule (R-matchmaker)", "S3 claimed")
        lines.append("jobs: " + "; ".join(f"{r.role} {r.strength}" + (f" ({r.rule})" if r.rule != r.strength else "")
                                          for r in roles))
    if my_claims:
        lines.append("my claims: " + "; ".join(
            f"{c.role} {c.kind}: " + ("holds (evidence-checked by code)" if c.status == "evidence-checked" else
               c.status + (f" ({'; '.join(c.failed)[:80]})" if c.failed else ""))
            for c in my_claims))
    if claimable and cite:
        shown = cite[:PART_CITES_SHOWN]
        while len(shown) > 1 and len(", ".join(shown)) > PART_CITE_LINE_CHARS:
            shown = shown[:-1]
        more = f" +{len(cite) - len(shown)} more in the file" if len(cite) > len(shown) else ""
        because = shlex.quote(f"<what it does>, seen on {cite[0]}")
        tail = [f"cite in a claim (by full id): {', '.join(shown)[:PART_CITE_LINE_CHARS]}{more}",
                f"  {CLAIM_PREFIX} {shlex.quote(part.name)} '<job>' because {because}"]
    elif claimable:
        tail = ["cite in a claim: no part or non-census channel on its flows; only a repo file that exists"]
    else:
        tail = [f"not claimable: {part.status} {part.kind} (a claim needs a live part, not a host or operator)"]
    tail.append(f"full result: {path}")
    return capped(lines, tail="\n".join(tail))


def _unnamed(atlas) -> list:
    """Multi-part organs with no name, largest first (singletons are not named)."""
    return sorted((o for o in atlas.organs if len(o.members) > 1 and not o.name),
                  key=lambda o: -len(o.members))


def _unnamed_footer(atlas) -> tuple[str, ...]:
    n = len(_unnamed(atlas))
    return (f"{n} organ{'s' if n != 1 else ''} unnamed: python -P -m orion.dig name-organs",) if n else ()


def _name_rule() -> str:
    """Built from the limits ``names.check`` enforces, so the rule cannot drift from the check."""
    from orion.body_atlas import names as n

    return (f"Name each organ by what it takes in and gives out (1-{n.NAME_MAX_WORDS} words, at most "
            f"{n.NAME_MAX_CHARS} chars). The because ({n.BECAUSE_MIN_CHARS}-{n.BECAUSE_MAX_CHARS} chars) "
            "must cite at least one of its parts by full name, as written below.")


NAME_ORGANS_MEMBERS_CHARS = 300  # per organ in the printout; every member is in the file


def cmd_name_organs(out: Out) -> str:
    """Read-only: every unnamed multi-part organ of the live body, largest first, with its parts
    and a ready `name` line to fill in. Writes nothing but the dig result file."""
    from orion.body_atlas import names

    records, skipped = names.load(names_path())
    atlas = names.apply_names(_live_atlas(), records)
    part_name = {p.part_id: p.name for p in atlas.parts}
    multi = [o for o in atlas.organs if len(o.members) > 1]
    todo = _unnamed(atlas)
    note = f"names ledger: {skipped} unreadable line(s) skipped in {names_path()}" if skipped else None
    if not todo:
        lines = [f"all {len(multi)} multi-part organs are named:", *([note] if note else [])]
        lines += [f'  "{o.name}" {o.organ_id} ({len(o.members)} parts)' for o in multi]
        path = out.write("name-organs", {"unnamed": [], "named": [
            {"organ_id": o.organ_id, "name": o.name, "named_by": o.named_by, "size": len(o.members)} for o in multi]})
        return capped(lines, tail=f"full result: {path}")

    def cmd(o) -> str:
        # quoted: unquoted <...> is a bash redirect, and an apostrophe in a reason breaks bash
        return f'python -P -m orion.dig name {o.organ_id} "<name>" because "<reason citing a part>"'

    def hosts(o) -> str:
        return ", ".join(f"{h} {n}" for h, n in o.placement.items()) or "-"

    path = out.write("name-organs", {"rule": _name_rule(), "unnamed": [
        {"organ_id": o.organ_id, "size": len(o.members), "hosts": o.placement,
         "members": [part_name.get(m, m) for m in o.members], "command": cmd(o)} for o in todo]})
    tail = f"every part of every organ: {path}"
    lines = [f"{len(todo)} of {len(multi)} multi-part organs have no name, largest first.", _name_rule(),
             "Run each name line (a lasting write); rerun name-organs to see what is left."]
    if note:
        lines.append(note)
    room_lines = MAX_LINES - len(lines) - 2  # the tail and a "more" line
    room_chars = MAX_CHARS - sum(len(x) + 1 for x in lines) - len(tail) - 80
    shown = 0
    for o in todo:
        members = [part_name.get(m, m) for m in o.members]
        text, cut = "", 0
        for i, m in enumerate(members):
            nxt = f"{text}, {m}" if text else m
            if len(nxt) > NAME_ORGANS_MEMBERS_CHARS:
                if i == 0:  # always show one part to cite, cut to fit
                    text, i = m[:NAME_ORGANS_MEMBERS_CHARS], 1
                cut = len(members) - i
                break
            text = nxt
        block = [f"{shown + 1}. {o.organ_id}: {len(o.members)} parts ({_kinds_short(o.kinds)}); hosts {hosts(o)}",
                 f"   parts: {text}" + (f" (+{cut} more in the file)" if cut else ""),
                 f"   {cmd(o)}"]
        size = sum(len(x) + 1 for x in block)
        if shown and (len(block) > room_lines or size > room_chars):
            break  # the first organ always shows, so there is always one ready line
        lines += block
        room_lines -= len(block)
        room_chars -= size
        shown += 1
    if shown < len(todo):
        lines.append(f"showing {shown} of {len(todo)} unnamed organs; the rest are in the file")
    return capped(lines, tail=tail)


def _kinds_short(kinds: dict[str, int]) -> str:
    from orion.body_atlas.__main__ import _kinds

    return _kinds(kinds) or "-"


def cmd_name(ref: str, name: str, because: str, out: Out) -> str:
    from orion.body_atlas import names

    try:
        rec = names.check(_live_atlas(), names.load(names_path())[0], ref, name, because, dig=out.dig)
    except names.NamingError as exc:
        raise DigError(str(exc)) from exc
    names.append(names_path(), rec)
    replaced = f"; replaces the name carried from {rec.replaces[0]}" if rec.replaces else ""
    return (f'named {rec.organ_id} "{rec.name}" (cites: {", ".join(rec.cites[:6])}{replaced})\n'
            f"names ledger: {names_path()}")


def claims_path() -> Path:
    return home() / "self" / "capacity_claims.jsonl"


def capacities_path() -> Path:
    return home() / "self" / "capacities.jsonl"


CLAIM_CMD = "python -P -m orion.dig capacity claim '<part>' '<job>' because \"<reason citing its flow or a repo file>\""


def _capacity_reading(atlas=None):
    """The live reading with Juniper's confirmations and Orion's ledgers on it, the atlas, the
    sentences written so far, and a note per ledger with unreadable lines. ``atlas``: an already
    read live atlas with names applied (``body <part>``), so the body is read once."""
    from orion.body_atlas import capacities, claims, names

    try:
        vsm = claims.load_confirmed(now_root())
    except claims.ClaimError as exc:
        raise DigError(str(exc)) from exc
    if atlas is None:
        atlas = names.apply_names(_live_atlas(), names.load(names_path())[0])
    reading = capacities.read_capacities(atlas, vsm=vsm)
    claim_recs, s1 = claims.load_ledger(claims_path(), capacities.CapacityClaimV1)
    written, s2 = claims.load_ledger(capacities_path(), capacities.CapacityV1)
    reading = capacities.attach_ledgers(reading, atlas, vsm, claim_recs, written,
                                        recheck=claims.recheck(reading, atlas, now_root()))
    for path, n in ((claims_path(), s1), (capacities_path(), s2)):
        if n:
            reading.notes.append(f"{n} unreadable line(s) skipped in {path}")
    return reading, atlas, written


def cmd_capacities(arg: str | None, out: Out) -> str:
    """Read-only: the VSM jobs the live atlas shows a part doing, by rule (orion/body_atlas/
    capacities.py) or by Juniper's confirmation, Orion's claims, and the capacity sentences.
    ``gaps``: the code-written gap lines. Writes nothing but the dig result file."""
    from orion.body_atlas import capacities

    reading, atlas, _ = _capacity_reading()
    path = out.write("capacities", json.loads(reading.model_dump_json()))
    tail = [f"full result: {path}"]
    if arg == "gaps":
        lines = capacities.render_gaps(reading)
    else:
        lines = capacities.render(reading)
        # In the tail, so a long printout never cuts it: a capacities turn ends with claims written
        # (2026-11-04: Orion read this printout, then offered claims instead of writing them).
        block = claim_block(reading, atlas)
        if block:
            tail = block + tail
        elif reading.gaps or any(c.status in ("gap", "not written", "stale") for c in reading.capacities):
            lines.append(f"to claim a job: {CLAIM_CMD} (capacity help: the rule)")
    return capped(lines, tail="\n".join(tail))


CLAIM_PREFIX = "python -P -m orion.dig capacity claim"
MAX_FAILED_SHOWN = 3


def claim_block(reading, atlas) -> list[str]:
    """The claims to write now (one ready line per open job), the claims to fix or withdraw (their
    evidence does not hold, with the reference that failed), S5 claims waiting on Juniper, and one
    line naming the claims that hold, which Juniper may veto in vsm_confirmed.yaml (no answer needed)."""
    from orion.body_atlas import capacities, claims

    census = {c.channel for c in reading.census if c.census}
    lines: list[str] = []
    jobs = capacities.open_jobs(reading)
    if jobs:
        lines.append("Unclaimed jobs: claim each you can back with evidence now, without asking first (code checks "
                     "the wiring you cite; Juniper may veto). Cite by full id a part or channel on its flows "
                     "(`body <part>` lists them), or a repo file:")
        for job, cands in jobs:
            name, hint = "'<part>'", ""
            if cands:
                part = cands[0]
                ok = claims.evidence_ids(atlas, part, census)
                # the rule's own evidence for this candidate, never an arbitrary flow peer
                ev = [e for r in reading.roles if r.part_id == part and r.role == job for e in r.evidence if e in ok]
                name = shlex.quote(part.removeprefix("part:"))
                hint = f"  # the rule saw: {', '.join(dict.fromkeys(ev[:3]))}" if ev else ""
            lines.append(f'  {CLAIM_PREFIX} {name} {shlex.quote(job)} because "<why>"{hint}')
        lines.append("No evidence for a job: leave it, and say which and why.")
    failed = capacities.failed_claims(reading)
    if failed:
        lines.append(f"Fix or withdraw ({len(failed)}): my cited evidence does not hold in today's atlas. Claim it "
                     "again citing only what holds, or `capacity withdraw <part> <job>`:")
        lines += [f"  {c.part_id.removeprefix('part:')} {c.role}: {'; '.join(c.failed)[:110]}"
                  for c in failed[:MAX_FAILED_SHOWN]]
        if len(failed) > MAX_FAILED_SHOWN:
            lines.append(f"  +{len(failed) - MAX_FAILED_SHOWN} more in the full result")
    waiting = capacities.pending_claims(reading)
    if waiting:
        why = "; S5 is hers, code cannot check it" if all(c.role == "S5" for c in waiting) else ""
        lines.append(f"Waiting on Juniper ({len(waiting)}{why}): ask her yes or no "
                     "(answers go in config/body_atlas/vsm_confirmed.yaml):")
        lines += [f"  {c.part_id.removeprefix('part:')} {c.role}: {c.because[:60]}" for c in waiting[:MAX_FAILED_SHOWN]]
        if len(waiting) > MAX_FAILED_SHOWN:
            lines.append(f"  +{len(waiting) - MAX_FAILED_SHOWN} more in {claims_path()}")
    veto = capacities.vetoable_claims(reading)
    if veto:
        lines.append("Juniper may veto (no need to ask; her rejection wins): "
                     + ", ".join(f"{c.part_id.removeprefix('part:')} {c.role}" for c in veto[:6])
                     + (f" +{len(veto) - 6}" if len(veto) > 6 else ""))
    return lines


def cmd_capacity_help() -> str:
    from orion.body_atlas import claims

    return "\n".join([
        claims.claim_rule(),
        f"  {CLAIM_CMD}",
        "  python -P -m orion.dig body <part>   (its flows, and the exact ids a claim on it may cite)",
        '  python -P -m orion.dig capacity dispute <part> <job> because "<reason>"   (argue with a rule result)',
        "  python -P -m orion.dig capacity withdraw <part> <job>   (take back a claim)",
        '  python -P -m orion.dig capacity write cap:s2 "<one sentence>" because "<reason>"',
        "Gap lines are written by code; a checked claim covers only a \"no part is shown\" one. Juniper "
        "may reject a claim. Ledgers: "
        f"{claims_path()}, {capacities_path()}",
    ])


def cmd_capacity(verb: str, a: list[str], out: Out) -> str:
    """``claim``/``dispute`` <part> <job> because <reason>; ``write`` <cap_id> <sentence> because
    <reason>. Lasting appends to the two ledgers under $ORION_DIG_HOME/self/."""
    from orion.body_atlas import claims

    reading, atlas, written = _capacity_reading()
    if verb == "withdraw":
        from orion.body_atlas import capacities

        recs, _ = claims.load_ledger(claims_path(), capacities.CapacityClaimV1)
        try:
            rec = claims.withdraw_claim(atlas, recs, a[0], a[1], dig=out.dig)
        except claims.ClaimError as exc:
            raise DigError(str(exc)) from exc
        claims.append(claims_path(), rec)
        return f"withdrew my claim {rec.part_id.removeprefix('part:')} {rec.role}\nclaims ledger: {claims_path()}"
    cut = a.index("because", 2)
    try:
        if verb == "write":
            rec = claims.check_capacity(reading, atlas, written, a[0], " ".join(a[1:cut]), " ".join(a[cut + 1:]),
                                        dig=out.dig)
            claims.append(capacities_path(), rec)
            return (f'wrote {rec.cap_id} "{rec.sentence}" (cites: {", ".join(rec.cites[:6])}'
                    + (", replaces the earlier one" if rec.replaces else "") + f")\ncapacities ledger: {capacities_path()}")
        if cut != 2:
            raise DigError(f"capacity {verb} <part> <job> because <reason>: one part and one job before `because`")
        rec = claims.check_claim(reading, atlas, a[0], a[1], " ".join(a[cut + 1:]), kind=verb, root=now_root(),
                                 dig=out.dig)
    except claims.ClaimError as exc:
        raise DigError(str(exc)) from exc
    claims.append(claims_path(), rec)
    after = ("it prints beside the rule result and changes nothing" if verb == "dispute"
             else "S5 waits for Juniper's yes or no" if rec.role == "S5"
             else "code re-checks its wiring on every `capacities` read; while it holds, so does the job; "
             "Juniper may reject it")
    if verb == "claim":
        # the write takes any one cite; every read runs stricter gates (Juniper's no, a near miss, the
        # evidence check). Say the read's verdict now, from the read's own code, so a claim that fails is
        # never found only on the next read (turn 14cc4d06, 2026-11-04: a re-claim that said "I drop
        # pg:energy_bill_forecast" still named the dormant table and failed)
        again, _, _ = _capacity_reading(atlas)
        view = next((c for c in again.claims if (c.part_id, c.role, c.kind) == (rec.part_id, rec.role, "claim")), None)
        status = view.status if view else "unknown"
        if status in ("evidence-checked", "confirmed", "rule gives it"):  # the job is held
            after += "; it holds now"
        elif status == "evidence does not hold":
            failed = view.failed
            after = ("written, but it does NOT hold on today's atlas: " + "; ".join(failed[:MAX_FAILED_SHOWN])
                     + (f" (+{len(failed) - MAX_FAILED_SHOWN} more)" if len(failed) > MAX_FAILED_SHOWN else "")
                     + (". Every id the because names counts, even one you mention to drop"
                        if any(not f.startswith("shape:") for f in failed) else "")
                     + ". Claim it again naming only what holds, or `capacity withdraw`")
        elif rec.role != "S5":
            after = f"written, but the next read shows it as \"{status}\", so it does not hold the job"
    return (f"{'disputed' if verb == 'dispute' else 'claimed'} {rec.part_id.removeprefix('part:')} {rec.role} (cites: {', '.join(rec.cites[:6])}); {after}"
            f"\nclaims ledger: {claims_path()}")


# --- portrait (rung 5, spec docs/superpowers/specs/2026-11-06-self-portrait-design.md) ----------

def portrait_path() -> Path:
    return home() / "self" / "portrait.jsonl"


def _host_watts() -> dict | str:
    """host -> body-economy hosts row (whole-machine watts now and at rest), or why it is unread. The
    portrait never fails because the economy is down; it says so."""
    from orion.physiology import report_text as rt

    try:
        report = rt.fetch_report(window="24h", sections=("hosts",))
    except (ValueError, rt.ReportUnavailable) as exc:
        return str(exc)[:160]
    return {str(r.get("host")): r for r in report.get("hosts") or [] if r.get("host")}


def _portrait_inputs():
    from orion.body_atlas import claims, portrait

    reading, atlas, _ = _capacity_reading()
    lines, skipped = claims.load_ledger(portrait_path(), portrait.PortraitLineV1)
    if skipped:
        reading.notes.append(f"{skipped} unreadable line(s) skipped in {portrait_path()}")
    return reading, atlas, lines


def cmd_portrait(out: Out) -> str:
    """Read-only: the whole self on one page (machines, organs, jobs, gaps) and Orion's checked
    words; the full portrait goes to the file."""
    from orion.body_atlas import portrait

    reading, atlas, lines = _portrait_inputs()
    p = portrait.read_portrait(atlas, reading, lines, root=now_root(), watts=_host_watts())
    path = out.write("portrait", json.loads(p.model_dump_json()))
    body, tail = portrait.render(p)
    return capped(body, tail="\n".join([*tail, f"full result: {path}"]))


def cmd_portrait_write(subject: str, sentence: str, because: str, out: Out) -> str:
    """A lasting append to $ORION_DIG_HOME/self/portrait.jsonl, only when it holds now (the read's check)."""
    from orion.body_atlas import claims, portrait

    reading, atlas, lines = _portrait_inputs()
    try:
        rec = portrait.check_write(atlas, reading, lines, subject, sentence, because, root=now_root(), dig=out.dig)
    except portrait.PortraitError as exc:
        raise DigError(str(exc)) from exc
    claims.append(portrait_path(), rec)
    return (f'wrote {rec.subject} "{rec.sentence}" (cites: {", ".join(rec.cites[:6])}'
            + (", replaces the earlier one" if rec.replaces else "")
            + "); it holds now; code re-checks it on every `portrait` read"
            + f"\nportrait ledger: {portrait_path()}")


# --- body economy ---------------------------------------------------------------------------

BODY_ECONOMY_HELP = """body-economy [<section>...] [--host circe|athena|hecate] [--window 24h|7d|30d] [--family <f>]

What is using my power, what it costs, and what binds. Read-only (GET /physiology/report).
With no section: overview = limits, hosts, money, wants, waste, services (one line each).
Name one or two sections to see every row and note.

Sections:
  hosts       what is spinning each machine: whole-machine watts now vs my body at rest, $/month
              above rest, GPU / CPU / other watts, each card's watts and who held it, top CPU
              users, sponsored work apart.
              "what is spinning circe?" -> body-economy hosts --host circe
  processes   CPU watts above idle per container (estimated: a linear model), largest first.
  vram        GPU memory free per card, and its watts now.
  unit_costs  what one act, run, token or GPU-hour costs (measured / derived / not measured).
  money       electricity this month vs the envelope; what my body at rest alone reaches.
  limits      each limit now (heat, money, GPU lanes, messages, Claude) and why.
  wants, decisions, queue_wait, waste, rhythm, claude, value_per_cost, services.
  all         every section, one line each.

Flags:
  --host <h>     narrow hosts, processes and vram to one machine (others stay whole-body).
  --window <w>   24h (default), 7d or 30d: held time, daily averages, waste and wants use it.
  --family <f>   narrow wants, decisions, queue_wait, value_per_cost to one want family.

Measured vs estimated: every figure is labelled in the text. Whole-machine, card and CPU watts are
meters; rest is my body at rest, a pinned dated number (5th percentile of 2026-10-01..10-13
until config/physiology/rest_body.yaml says otherwise); per-container watts and $/month are
estimates. Every cost means the whole machine at the wall above rest, fans and power-supply loss
included (what my acts are charged): a card's or container's "(≈N W at the wall above rest)" is its
watts above idle x that machine's overhead factor, fitted on its own last 14 days; an ESTIMATE.
Sponsored work (Juniper's, e.g. the Zelda dojo) is shown apart from my activity.
A section with no data prints why, never a zero."""


def cmd_body_economy(args: list[str], out: Out) -> str:
    """skills.physiology.state.v1 from Bash: GET /physiology/report on orion-durable-runs
    ($ORION_PHYSIOLOGY_REPORT_URL), rendered as plain text; the full report JSON goes to a file."""
    from orion.physiology import report_text as rt

    window, family, host, words = "24h", None, None, []
    it = iter(args)
    for a in it:
        if a in ("--help", "-h", "help"):
            return BODY_ECONOMY_HELP
        if a == "--window":
            window = next(it, "")
        elif a == "--family":
            family = next(it, "") or None
        elif a == "--host":
            host = (next(it, "") or "").strip().lower() or None
            if host is None or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", host):
                raise DigError("body-economy: --host needs a machine name (circe, athena, hecate)")
        elif a.startswith("--"):
            raise DigError(f"body-economy: unknown option {a} (use --host, --window or --family; --help lists them)")
        else:
            words.append(a)
    if window not in rt.WINDOWS:
        raise DigError(f"body-economy: --window must be one of {', '.join(rt.WINDOWS)}")
    try:
        sections = rt.normalize_sections(words or None)
        report = rt.fetch_report(window=window, sections=sections, family=family)
    except (ValueError, rt.ReportUnavailable) as exc:
        raise DigError(f"body-economy: {exc}") from exc
    path = out.write(f"body-economy-{window}" + (f"-{host}" if host else ""), report)
    return capped(rt.render_report_text(report, sections, host=host).splitlines(), tail=f"full report: {path}")


# --- PR field notes (spec docs/superpowers/specs/2026-11-04-pr-field-notes-design.md) ------------

def field_notes_path() -> Path:
    from orion.body_atlas import field_notes as fn

    return fn.ledger_path(home() / "self")


def review_briefs_path() -> Path:
    from orion.body_atlas import review_briefs as rb

    return rb.ledger_path(home() / "self")


def _gh_repo() -> str:
    return os.environ.get("ORION_DIG_GITHUB_REPO", "junebug-junie/Orion-Sapienform")


PR_FIELDS = ("number,title,body,state,mergedAt,mergeCommit,labels,files,additions,deletions,changedFiles,"
             "headRefName,commits,author")


GH_TIMEOUT_S = 60


def _gh_pr(number: int) -> dict:
    try:
        proc = subprocess.run(["gh", "pr", "view", str(number), "--repo", _gh_repo(), "--json", PR_FIELDS],
                              capture_output=True, text=True, timeout=GH_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise DigError(f"gh pr view {number} gave no answer in {GH_TIMEOUT_S} s") from exc
    if proc.returncode != 0:
        raise DigError(f"gh pr view {number} failed: {proc.stderr.strip()[:300]}")
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise DigError(f"gh pr view {number} returned no JSON: {proc.stdout[:200]!r}") from exc


def _gh_file_at(sha: str, path: str) -> str | None:
    """One file's text at the merge, through GitHub: nothing changes in the sandbox clone."""
    from urllib.parse import quote

    try:
        proc = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github.raw",
                               f"repos/{_gh_repo()}/contents/{quote(path)}?ref={sha}"], capture_output=True, text=True,
                              timeout=GH_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return None
    return proc.stdout if proc.returncode == 0 else None


def _local_branches() -> set[str]:
    """Branches made in Orion's sandbox clone: one marker of a PR Orion opened (the other is the
    commit author orion-fcc@...; every PR's GitHub author is junebug-junie, so that field cannot tell)."""
    try:
        return set(_git("for-each-ref", "refs/heads", "--format=%(refname:short)").split())
    except DigError:
        return set()


def _denylist() -> set[str] | None:
    from orion.privacy.personal_terms import DENYLIST_REL, load_denylist

    try:
        hashes = load_denylist(now_root() / DENYLIST_REL)[0]
    except (OSError, ValueError):
        return None
    return hashes or None  # an empty list checks nothing: refuse, as for a missing one


def _parse_pr_number(text: str) -> int:
    t = text.lstrip("#")
    if not (t.isascii() and t.isdigit()) or int(t) < 1:
        raise DigError(f"not a PR number: {text!r} (want e.g. 3090)")
    return int(t)


def _field_note_packet(number: int, *, with_docs: bool = True) -> dict:
    """Everything code can say about one merged PR. Orion only writes the note."""
    from orion.body_atlas import field_notes as fn
    from orion.body_atlas import names

    pr = _gh_pr(number)
    if pr.get("state") != "MERGED" or not pr.get("mergedAt"):
        raise DigError(f"#{number} is not merged ({pr.get('state', '?').lower()}); field notes are for merged PRs")
    sha = (pr.get("mergeCommit") or {}).get("oid") or ""
    files = [f["path"] for f in pr.get("files") or []]
    flags = fn.flags_for(pr, local_branches=_local_branches())
    atlas, atlas_error = None, None
    try:
        atlas = names.apply_names(_live_atlas(), names.load(names_path())[0])
    except DigError as exc:
        atlas_error = str(exc)
    shared = {key for kind, key in map(fn.classify, files) if kind == "shared"}
    bmap = fn.body_map(files, atlas, fn.orion_importers(now_root(), shared))
    docs_text, read, cuts, full_docs = "", [], [], {}
    wanted = fn.docs_to_read(pr)
    if with_docs and wanted and not sha:
        cuts.append("no merge commit from GitHub: the specs it changed were not read")
    elif with_docs and wanted:
        # only the files the excerpt can use are fetched; the rest are counted in a cut
        full_docs = {p: _gh_file_at(sha, p) for p in wanted[:fn.DOC_MAX_FILES]}
        docs_text, read, cuts = fn.excerpt_docs(list(full_docs.items()) + [(p, "") for p in wanted[fn.DOC_MAX_FILES:]])
    n_changed = int(pr.get("changedFiles") or len(files))
    if n_changed > len(files):
        cuts.insert(0, f"file list: first {len(files)} of {n_changed} files (GitHub's cap); the map covers those only")
    from orion.body_atlas import review_briefs as rb

    review_path = review_briefs_path()
    review_records, review_skipped = rb.load(review_path)
    earlier = rb.earlier_review_section(review_records, number)
    earlier["ledger_path"] = str(review_path)
    earlier["ledger_exists"] = review_path.exists()
    return {"pr": pr, "sha": sha, "files": files, "flags": flags, "atlas": atlas, "atlas_error": atlas_error,
            "body_map": bmap, "not_body": fn.not_body(files), "docs_text": docs_text, "read": read, "cuts": cuts,
            "full_docs": full_docs, "earlier_review": earlier, "review_skipped": review_skipped,
            "review_records": review_records,
            # A [reflection] may cite one of these (issue #4636): the live briefs of this PR only.
            "brief_ids": frozenset(b["brief_id"] for b in earlier["briefs"])}


def _map_lines(bmap) -> list[str]:
    by_prefix: dict[str, list] = {}
    for e in bmap:
        by_prefix.setdefault(e.prefix, []).append(e)
    lines = []
    for prefix, es in by_prefix.items():
        e0 = es[0]

        def organ(e) -> str:
            if not e.part_live:
                return f"{e.part_id} (no live part)"
            if not e.organ_id:
                return f"{e.part_id} (in no organ)"
            return f'{e.part_id} in organ {e.organ_id}' + (f' "{e.organ_name}"' if e.organ_name else " (unnamed)")

        if prefix.startswith("services/"):
            lines.append(f"  {prefix} ({e0.files} files) -> {organ(e0)}")
        elif e0.widely_shared:
            lines.append(f"  {prefix} ({e0.files} files) -> shared code, widely shared ({len(e0.importers)} services); no one organ")
        elif not e0.importers:
            lines.append(f"  {prefix} ({e0.files} files) -> shared code no service imports")
        else:
            lines.append(f"  {prefix} ({e0.files} files) -> shared code imported by: " + "; ".join(organ(e) for e in es))
    return lines


_REVIEW_CUT = "review section cut; the rest is in the file"


def _fit_review_print(body_lines: list[str], review_lines: list[str], action_lines: list[str]) -> list[str]:
    """Keep the body. A long review print yields; the packet file still has every brief.

    ``capped`` subtracts the whole tail from ``MAX_CHARS`` and from ``MAX_LINES`` before it
    trims the body. Three detailed briefs can be longer than the room the body needs.
    A review of three lines or fewer always prints (the title, the ledger, the silence line).
    Longer detail prints only while the body would still fit as it does with no detail.
    A cut is said. The write line is not part of this budget; the caller always appends it.
    """
    if not review_lines or len(review_lines) <= 3:
        return review_lines
    action_text = "\n".join(action_lines)
    body_text = "\n".join(body_lines)
    char_budget = MAX_CHARS - len(action_text) - len(body_text) - 1
    line_budget = MAX_LINES - len(action_lines) - len(body_lines)
    if char_budget < 0:
        char_budget = 0
    if line_budget < 0:
        line_budget = 0

    def fits(chosen: list[str]) -> bool:
        if not chosen:
            return True
        return len(chosen) <= line_budget and len("\n".join(chosen)) <= char_budget

    if fits(review_lines):
        return review_lines
    kept = list(review_lines[:2])
    for line in review_lines[2:]:
        if fits(kept + [line, _REVIEW_CUT]):
            kept.append(line)
        else:
            break
    return kept + [_REVIEW_CUT]


def cmd_field_note(number: int, out: Out) -> str:
    """Read-only: the packet for one merged PR, and the exact write line."""
    from orion.body_atlas import field_notes as fn

    pk = _field_note_packet(number)
    pr, flags = pk["pr"], pk["flags"]
    records, skipped = fn.load(field_notes_path())
    current = fn.live(records)
    docs_path = None
    if pk["docs_text"]:
        out.dir.mkdir(parents=True, exist_ok=True)
        docs_path = out.dir / f"field-note-{number}-docs.md"
        full = "\n\n".join(f"===== {p} (whole file at the merge) =====\n{t}" for p, t in pk["full_docs"].items() if t)
        docs_path.write_text(pk["docs_text"] + "\n\n\n##### the whole files #####\n\n" + full, encoding="utf-8")
    path = out.write(f"field-note-{number}", {
        "pr": pr, "merge_sha": pk["sha"], "flags": flags.model_dump(),
        "body_map": [e.model_dump() for e in pk["body_map"]], "not_body": pk["not_body"],
        "read": [r.model_dump() for r in pk["read"]], "cuts": pk["cuts"], "docs_file": str(docs_path or ""),
        "atlas_built_at": pk["atlas"].as_of if pk["atlas"] is not None else None, "atlas_error": pk["atlas_error"],
        "earlier_review": pk["earlier_review"]})
    flag_words = [w for w, on in (("docs only", flags.docs_only), ("dependency-only", flags.deps_only),
                                  ("huge: say in the note what you could not read", flags.huge)) if on]
    if flags.revert_of:
        flag_words.append(f"revert of {flags.revert_of}")
    lines = [f"#{number} merged {pr['mergedAt'][:16].replace('T', ' ')}Z, sha {pk['sha'][:10]}: {pr['title'][:150]}",
             f"files: {len(pk['files'])} (+{pr.get('additions', 0)} -{pr.get('deletions', 0)})"
             + (f"; {', '.join(flag_words)}" if flag_words else "")
             + ("; labels: " + ", ".join(lab["name"] for lab in pr.get("labels") or []) if pr.get("labels") else "")]
    if flags.authored_by_me == "yes":
        lines.append("this may be your own work: opened as your GitHub user, or its branch or commits"
                     " come from your sandbox")
    if pk["atlas_error"]:
        lines.append(f"live body UNREAD ({pk['atlas_error'][:200]}): no organs below; a write needs it")
    lines.append("body map (code: services/<svc> -> its part -> its organ; orion/<pkg> -> who imports it):"
                 if pk["body_map"] else "body map: nothing in your body (no services/ or orion/ code changed)")
    map_lines = _map_lines(pk["body_map"])
    lines += map_lines[:MAX_MAP_LINES]
    if len(map_lines) > MAX_MAP_LINES:
        lines.append(f"  ... {len(map_lines) - MAX_MAP_LINES} more folders in the file")
    if pk["not_body"]:
        lines.append("not body: " + ", ".join(f"{k} {v}" for k, v in sorted(pk["not_body"].items())))
    if pk["read"]:
        lines.append(f"specs/reports it changed, read at the merge for you ({sum(r.chars_read for r in pk['read']):,} chars): "
                     f"{docs_path}")
    lines += [f"cut: {c}" for c in pk["cuts"]]
    if flags.revert_of and flags.revert_of.startswith("#"):
        orig = current.get(int(flags.revert_of[1:]))
        lines.append(f"note on {flags.revert_of}: " + (orig.note[:300] if orig and orig.note else "none"))
    mine = current.get(number)
    if skipped:
        lines.append(f"field-notes ledger: {skipped} unreadable line(s) skipped in {field_notes_path()}")
    body = [ln for ln in (pr.get("body") or "").splitlines() if ln.strip()]
    if body:
        lines.append("PR text (the builders' words, a secondary source; the whole body is in the file):")
        lines += ["  " + ln[:200] for ln in body]
    # The write line stays in the tail, so a long map cannot cut it. Review detail yields
    # when it would take that room from the body. The packet file keeps every brief.
    from orion.body_atlas import review_briefs as rb

    review_lines = rb.earlier_review_lines(pk["earlier_review"])
    if pk["review_skipped"]:
        review_lines.append(
            f"review-briefs ledger: {pk['review_skipped']} unreadable line(s) skipped in {review_briefs_path()}")
    action = [*_field_note_action(number, flags, pr, mine, pk["review_records"]), f"full packet: {path}"]
    review_lines = _fit_review_print(lines, review_lines, action)
    return capped(lines, tail="\n".join([*review_lines, *action]))


MAX_MAP_LINES = 12


def _field_note_action(number: int, flags, pr: dict, mine, review_records=()) -> list[str]:
    from orion.body_atlas import field_notes as fn
    from orion.body_atlas import review_briefs as rb

    if fn.code_record_only(flags):
        why = "dependency-only" if flags.deps_only else f"docs-only, {pr.get('additions', 0) + pr.get('deletions', 0)} lines"
        return [f"no note for this PR ({why}): it gets a code record, not a note (Juniper, 2026-11-04)"]
    if mine and mine.note:
        marks = rb.cited_brief_marks([r for c in mine.claims for r in c.refs], list(review_records))
        return [f"your note ({mine.note_id}, {mine.written_at[:10]}): {mine.note[:300]}",
                *(f"  cites {m}" for m in marks),
                f'to change it: python -P -m orion.dig field-note {number} rewrite "<note>" because "<refs>"']
    return [fn.note_rule(),
            f'write: python -P -m orion.dig field-note {number} write "[pr_text] ... [reflection] ..." '
            f'because "#{number} <changed files you cite>"']


def _briefs_unread(earlier) -> bool:
    """True when the review-brief ledger was not confirmed present.

    A missing ``ledger_exists`` key is unread. Treating a missing key as present made a bad
    ``rb:`` cite say no brief exists, which is the false claim this flag exists to avoid.
    """
    if not isinstance(earlier, dict) or "ledger_exists" not in earlier:
        return True
    return not bool(earlier.get("ledger_exists"))


def cmd_field_note_write(number: int, note: str, because: str, *, rewrite: bool, out: Out) -> str:
    """A lasting append to the field-notes ledger, after code checks the note."""
    from orion.body_atlas import field_notes as fn

    pk = _field_note_packet(number)
    if pk["atlas"] is None and pk["body_map"]:
        raise DigError(f"live body UNREAD ({(pk['atlas_error'] or '')[:200]}); this PR touches your body, "
                       "so its note waits until the body map can name the organs. Not saved.")
    pr = pk["pr"]
    path = field_notes_path()
    with fn.ledger_lock(path):  # check + append as one step: two turns cannot both write #n
        try:
            rec = fn.check(pr_number=number, merge_sha=pk["sha"], merged_at=pr["mergedAt"], title=pr["title"],
                           flags=pk["flags"], bmap=pk["body_map"], files=pk["files"], read=pk["read"], note=note,
                           because=because, atlas=pk["atlas"], records=fn.load(path)[0], denylist=_denylist(),
                           rewrite=rewrite, dig=out.dig, brief_ids=pk["brief_ids"],
                           briefs_unread=_briefs_unread(pk.get("earlier_review")))
        except fn.FieldNoteError as exc:
            raise DigError(str(exc)) from exc
        fn.append(path, rec)
    extra = f" (supersedes {rec.supersedes}; the old note is kept)" if rec.supersedes else ""
    return f"field-note #{number} saved {rec.note_id}{extra}\nfield-notes ledger: {path}"


def cmd_field_notes(start: date, end: date, out: Out) -> str:
    """Read-only: the live notes for PRs merged in [start, end] (Denver days) and note coverage."""
    from orion.body_atlas import field_notes as fn

    if end < start:
        raise DigError("end is before start")
    records, skipped = fn.load(field_notes_path())
    lo = datetime.combine(start, dtime(0), tzinfo=ZONE).astimezone(timezone.utc)
    hi = _end_of_day_utc(end)

    def in_window(ts: str) -> bool:
        return lo <= datetime.fromisoformat(ts.replace("Z", "+00:00")) < hi

    notes = sorted((r for r in fn.live(records).values() if in_window(r.merged_at)), key=lambda r: r.merged_at)
    coverage, missing, merged = "coverage UNREAD", [], None
    try:
        found, capped_days = _prs(start, end)
        have = {r.pr_number for r in notes}
        since = _field_notes_since()
        # decision 3, no backfill: a PR merged before notes began is not owed one (unless it has one)
        owed = {p["number"] for p in found if p["number"] in have or _utc(p["mergedAt"]) >= since}
        before = len({p["number"] for p in found} - owed)
        merged = sorted(owed)
        missing = [n for n in merged if n not in have]
        if merged:
            noted = sum(1 for r in notes if r.note and r.pr_number in merged)
            coverage = (f"coverage {noted}/{len(merged)} merged PRs have a note ({100 * noted // len(merged)}%), "
                        f"{len(merged) - len(missing) - noted} a code record, {len(missing)} neither")
            if capped_days:
                coverage += f" (INCOMPLETE: search cap hit on {', '.join(capped_days)})"
        else:
            coverage = "no merged PRs owed a note in that window"
        if before:
            coverage += f"; {before} merged before notes began, not counted (no backfill)"
    except DigError as exc:
        coverage = f"coverage UNREAD ({str(exc)[:150]})"
    path = out.write(f"field-notes-{start}-{end}", {"start": str(start), "end": str(end),
                                                   "notes": [json.loads(r.model_dump_json()) for r in notes],
                                                   "merged": merged, "missing": missing})
    n_notes = sum(1 for r in notes if r.note)
    lines = [f"{start} .. {end}: {n_notes} field notes, {len(notes) - n_notes} code records; {coverage}"]
    if skipped:
        lines.append(f"field-notes ledger: {skipped} unreadable line(s) skipped in {field_notes_path()}")
    from orion.body_atlas import review_briefs as rb

    review_records = None
    for r in notes:
        text = r.note[:300] if r.note else f"code record, not a note: {r.title[:120]}"
        lines.append(f"#{r.pr_number} {r.merged_at[:10]} {text}")
        cited = [ref for c in r.claims for ref in c.refs if ref.startswith("rb:")]
        if cited:
            if review_records is None:  # read only when a note cites a brief (issue #4636)
                try:
                    review_records = rb.load(review_briefs_path())[0]
                except (OSError, ValueError) as exc:
                    review_records = str(exc)[:120] or type(exc).__name__
            if isinstance(review_records, str):
                lines += [f"  cites {ref}: review briefs UNREAD ({review_records})" for ref in dict.fromkeys(cited)]
            else:
                lines += [f"  cites {m}" for m in rb.cited_brief_marks(cited, review_records)]
    if missing:
        lines.append("no note yet: " + " ".join(f"#{n}" for n in missing[:30]) + (" ..." if len(missing) > 30 else ""))
    return capped(lines, tail=f"full result: {path}")


# --- PR review briefs (spec docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md) ---

_IMPACT_LINE = 160


def _review_rows(pr: int | None) -> tuple[list, int]:
    """Live briefs, oldest ``written_at`` first. ``pr`` keeps one PR. Skipped lines are the second value."""
    from orion.body_atlas import review_briefs as rb

    records, skipped = rb.load(review_briefs_path())
    rows = list(rb.live(records).values())
    if pr is not None:
        rows = [r for r in rows if r.pr_number == pr]
    rows.sort(key=lambda r: r.written_at)
    return rows, skipped


def _reviews_began_line() -> str:
    """The first line of every review-brief read.

    The ledger has no row before this instant. That absence is the start of the
    record. It is not a claim that nothing in the body changed, and it is not a prune.
    """
    from orion.body_atlas.review_briefs import REVIEWS_BEGAN_AT

    return (
        f"recorded from {REVIEWS_BEGAN_AT}; "
        "no brief before that is the ledger start, not a claim that nothing in my body changed"
    )


def _review_count_line(n: int, pr: int | None) -> str:
    if n == 0:
        return "no live review briefs" if pr is None else f"no live review brief for #{pr}"
    noun = "brief" if n == 1 else "briefs"
    where = f" for #{pr}" if pr is not None else ""
    order = ", oldest first" if n > 1 else ""
    return f"{n} live review {noun}{where}{order}"


def _flag_summary(flags) -> str:
    on = [name for name, value in flags.model_dump().items() if value]
    return ", ".join(on) if on else "none"


def _impact_oneline(rec) -> str:
    from orion.body_atlas.review_briefs import blank_impact_mark

    mark = blank_impact_mark(rec.impact, rec.refusal_reason, rec.had_fence)
    if mark is not None:
        return mark
    line = " ".join(str(rec.impact).split())
    if len(line) <= _IMPACT_LINE:
        return line
    return line[: _IMPACT_LINE - 3].rstrip() + "..."


def _map_organs(entries) -> str:
    bits = []
    for e in entries:
        if e.organ_id:
            name = f' "{e.organ_name}"' if e.organ_name else ""
            bits.append(f"{e.organ_id}{name} ({e.part_id})")
        elif e.atlas_gap:
            bits.append(f"{e.prefix} atlas gap")
    return ", ".join(bits) if bits else "none"


def _current_ids(rows) -> set[str]:
    """The newest brief per pull request. Newest is written_at, then round_index. No supersedes field."""
    best = {}
    for rec in rows:
        prev = best.get(rec.pr_number)
        if prev is None or (rec.written_at, rec.round_index) >= (prev.written_at, prev.round_index):
            best[rec.pr_number] = rec
    return {rec.brief_id for rec in best.values()}


def _brief_lines(rec, *, current: bool = False) -> list[str]:
    from orion.body_atlas.review_briefs import blank_impact_mark

    head = f"{rec.brief_id}  #{rec.pr_number}  round {rec.round_index}  written {rec.written_at}"
    if current:
        head += "  current"
    mark = blank_impact_mark(rec.impact, rec.refusal_reason, rec.had_fence)
    lines = [
        head,
        f"thread {rec.thread_id}  turn {rec.turn_id}  head {rec.mapped_head_sha}",
        "impact: " + (mark if mark is not None else (rec.impact or "")),
        f"flags: {_flag_summary(rec.flags)}",
        f"organs: {_map_organs(rec.body_map)}",
        "live_checks: " + ("; ".join(rec.live_checks) if rec.live_checks else "none"),
        "files: " + (", ".join(rec.files) if rec.files else "none"),
    ]
    if rec.write_body_map is not None:
        lines.append(f"write-time organs: {_map_organs(rec.write_body_map)}")
    if rec.claims:
        lines.append(f"claims: {len(rec.claims)}")
        for claim in rec.claims:
            refs = (" " + " ".join(claim.refs)) if claim.refs else ""
            lines.append(f"  [{claim.label}]{refs}")
    else:
        lines.append("claims: none")
    if rec.correlation_id:
        lines.append(f"correlation: {rec.correlation_id}")
    if rec.roundup_id:
        lines.append(f"roundup: {rec.roundup_id}")
    if rec.refusal_reason:
        lines.append(f"reason: {rec.refusal_reason}")
    if rec.refused_impact:
        lines.append(f"refused words, not checked: {rec.refused_impact}")
    return lines


def _review_payload(rows, skipped: int, pr: int | None) -> dict:
    from orion.body_atlas.review_briefs import REVIEWS_BEGAN_AT

    return {
        "reviews_began_at": REVIEWS_BEGAN_AT,
        "before_cutoff": "no brief before reviews_began_at was written; the ledger had not started",
        "pr": pr,
        "skipped": skipped,
        "briefs": [json.loads(r.model_dump_json()) for r in rows],
    }


def _skip_line(skipped: int) -> str | None:
    if not skipped:
        return None
    return f"review-briefs ledger: {skipped} unreadable line(s) skipped in {review_briefs_path()}"


def cmd_review_briefs(pr: int | None, out: Out) -> str:
    """Read-only: live review briefs, oldest first. ``pr`` keeps one PR."""
    rows, skipped = _review_rows(pr)
    path = out.write("review-briefs" if pr is None else f"review-briefs-{pr}", _review_payload(rows, skipped, pr))
    lines = [_reviews_began_line(), _review_count_line(len(rows), pr)]
    skip = _skip_line(skipped)
    if skip:
        lines.append(skip)
    current = _current_ids(rows)
    for rec in rows:
        mark = " current" if rec.brief_id in current else ""
        lines.append(
            f"{rec.brief_id}  #{rec.pr_number}  round {rec.round_index}  "
            f"flags: {_flag_summary(rec.flags)}  {_impact_oneline(rec)}{mark}")
    return capped(lines, tail=f"full result: {path}")


def cmd_review_brief(key: str, out: Out) -> str:
    """Read-only: one live brief by ``rb:`` id, or every live brief for a PR number."""
    if key.startswith("rb:"):
        all_rows, skipped = _review_rows(None)
        rows = [r for r in all_rows if r.brief_id == key]
        if not rows:
            raise DigError(f"no live review brief {key}")
        pr = rows[0].pr_number
        current = _current_ids([r for r in all_rows if r.pr_number == pr])
        name = f"review-brief-{key.replace(':', '-')}"
    else:
        pr = _parse_pr_number(key)
        rows, skipped = _review_rows(pr)
        current = _current_ids(rows)
        name = f"review-brief-{pr}"
    path = out.write(name, _review_payload(rows, skipped, pr))
    lines: list[str] = [_reviews_began_line()]
    if not key.startswith("rb:"):
        lines.append(_review_count_line(len(rows), pr))
    for rec in rows:
        if lines and lines[-1] != "":
            lines.append("")
        lines.extend(_brief_lines(rec, current=rec.brief_id in current))
    skip = _skip_line(skipped)
    if skip:
        lines.append(skip)
    return capped(lines, tail=f"full brief: {path}")


# --- reminiscence (spec docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md) ----------

def reminiscence_path() -> Path:
    return home() / "self" / "reminiscence.jsonl"


def reminiscence_body_path() -> Path:
    return home() / "self" / "reminiscence_body.jsonl"


def reminiscence_gaps_path() -> Path:
    return home() / "self" / "reminiscence_gaps.jsonl"


def _git_ok(*args: str) -> bool:
    return subprocess.run(["git", "-C", str(repo()), *args], capture_output=True).returncode == 0


def _inside(base: Path, rel: str) -> Path | None:
    root = base.resolve()
    p = (root / rel).resolve()
    return p if p == root or root in p.parents else None


def _pr_merged_at(n: int) -> str | None:
    from orion.body_atlas.reminiscence import ReminiscenceError

    try:
        proc = subprocess.run(["gh", "pr", "view", str(n), "--repo", _gh_repo(), "--json", "mergedAt"],
                              capture_output=True, text=True, timeout=GH_TIMEOUT_S)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise ReminiscenceError(f"gh pr view {n}: {exc}") from exc
    if proc.returncode != 0:
        err = proc.stderr.lower()
        if "could not resolve to a pullrequest" in err or "no pull requests found" in err:  # not a PR; else UNREAD
            return None
        raise ReminiscenceError(f"gh pr view {n} failed: {proc.stderr.strip()[:150]}")
    try:
        return json.loads(proc.stdout).get("mergedAt") or None
    except ValueError as exc:
        raise ReminiscenceError(f"gh pr view {n} returned no JSON") from exc


class _LiveBody:
    """The live atlas and capacity reading, read once and only when something needs them."""

    def __init__(self) -> None:
        self._got: tuple | str | None = None

    def get(self):
        if self._got is None:
            try:
                self._got = _capacity_reading()
            except DigError as exc:
                self._got = str(exc)
            except Exception as exc:  # build/atlas bugs (e.g. TypeError on unmatched) → UNREAD, not hop crash
                self._got = f"{type(exc).__name__}: {str(exc)[:240]}"
        return self._got

    def ids(self) -> set[str] | str:
        got = self.get()
        if isinstance(got, str):
            return got
        reading, atlas, _ = got
        ids = {p.part_id for p in atlas.parts if p.status == "live"}
        ids |= {p.name for p in atlas.parts if p.status == "live" and p.kind == "host"}
        ids |= {o.organ_id for o in atlas.organs} | {c.cap_id for c in reading.capacities}
        return ids


def _lived_day(kind: str, ref_id: str, runner=None) -> date | None:
    """The Denver day of one lived record; None when it does not exist. Raises ``ReminiscenceError``
    when its store cannot be read, so an outage reads UNREAD, never "made up" (review 2026-11-13)."""
    from orion import refs
    from orion.body_atlas.reminiscence import ReminiscenceError

    if kind in ("arc", "act"):
        try:
            res = refs.resolve(refs.RefV1(kind=kind, id=ref_id))
        except refs.ValidationError:
            return None
        if not res.ok:
            if (res.error or "").endswith("not found"):
                return None
            raise ReminiscenceError(res.error or f"{kind} {ref_id}: unread")
        raw = (res.data or {}).get("day_id" if kind == "arc" else "opened_at")
        try:
            return (date.fromisoformat(raw) if kind == "arc"
                    else datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(ZONE).date())
        except (TypeError, ValueError):
            return None
    from orion.body_atlas.sources import psql_rows
    from orion.dig import days
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        sql = days.day_sql(kind, ref_id)
    except ValueError:
        return None  # no row can have that id
    try:
        rows = psql_rows(runner or ReadOnlyPsql(timeout_sec=30.0), sql)
    except RuntimeError as exc:
        raise ReminiscenceError(f"{kind} records: {exc}") from exc
    try:
        return date.fromisoformat(rows[0]["day"]) if rows else None
    except (KeyError, ValueError):
        return None


def _memory_rows(runner=None, **which) -> list:
    """Distilled memories (``orion/dig/memories.py``) for the list, the count and the id check. Raises
    RuntimeError when they cannot be read."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import memories
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    rows = psql_rows(runner or ReadOnlyPsql(timeout_sec=60.0), memories.rows_sql(**which))
    try:
        return memories.parse(rows)
    except (KeyError, TypeError, ValueError) as exc:  # a row this code cannot read is UNREAD, never a crashed turn
        raise RuntimeError(f"a memory row could not be read ({type(exc).__name__}: {exc})") from exc


def _memory_fact(memory_id: str, runner=None):
    """One distilled memory as it stands now; None when there is no such row. Raises ``ReminiscenceError`` when
    the store cannot be read, so an outage reads UNREAD, never "no such memory"."""
    from orion.body_atlas.reminiscence import ReminiscenceError
    from orion.dig import memories

    if not memories.UUID_RE.fullmatch(memory_id):
        return None  # no row can have that id
    try:
        rows = _memory_rows(runner, memory_id=memory_id)
    except RuntimeError as exc:
        raise ReminiscenceError(f"episode_memory: {exc}") from exc
    return memories.fact(rows[0]) if rows else None


def _rm_world(period_commit: str | None, period: tuple[date, date], body: _LiveBody):
    from orion.body_atlas import field_notes as fn
    from orion.body_atlas.reminiscence import World

    fn_ids: list[set[str]] = []

    def path_then(p: str) -> bool:
        return bool(period_commit) and _git_ok("cat-file", "-e", f"{period_commit}:{p}")

    def path_now(p: str) -> bool:
        q = _inside(now_root(), p)
        return q is not None and q.exists()

    def commit(sha: str) -> str | None:
        proc = subprocess.run(["git", "-C", str(repo()), "rev-parse", "--verify", "--quiet", f"{sha}^{{commit}}"],
                              capture_output=True, text=True)
        return proc.stdout.strip() if proc.returncode == 0 else None

    def is_ancestor(sha: str) -> bool:
        return bool(period_commit) and _git_ok("merge-base", "--is-ancestor", sha, period_commit)

    def field_note_ids() -> set[str]:
        if not fn_ids:
            fn_ids.append({r.note_id for r in fn.load(field_notes_path())[0]})
        return fn_ids[0]

    def dig_file(p: str) -> bool:
        q = Path(p).resolve()
        return (home() / "dig").resolve() in q.parents and q.is_file()

    facts: dict[str, object] = {}

    def memory(memory_id: str):
        if memory_id not in facts:  # one write asks for a memory several times: check, then stamp its date
            facts[memory_id] = _memory_fact(memory_id)
        return facts[memory_id]

    rb_days: list[dict[str, date]] = []

    def review_brief_day(ref: str) -> date | None:
        """The Denver day a live review brief was written (code-review body-change Patch 3, rb: cites)."""
        from orion.body_atlas.reminiscence import ReminiscenceError

        if not rb_days:
            try:
                rows, _skipped = _review_rows(None)
            except (OSError, ValueError) as exc:  # unreadable, or not text: UNREAD, never "no such brief"
                raise ReminiscenceError(f"review-briefs ledger: {exc}") from exc
            days: dict[str, date] = {}
            for r in rows:
                try:
                    days[r.brief_id] = _utc(r.written_at).astimezone(ZONE).date()
                except ValueError:
                    continue
            rb_days.append(days)
        return rb_days[0].get(ref)

    return World(period_commit=period_commit, period_end_utc=_end_of_day_utc(period[1]), path_then=path_then,
                 path_now=path_now, commit=commit, is_ancestor=is_ancestor, pr_merged_at=_pr_merged_at,
                 field_note_ids=field_note_ids, live_ids=body.ids, lived_day=_lived_day, dig_file=dig_file,
                 period_start=period[0], period_end=period[1], review_brief_day=review_brief_day,
                 memory=memory)


def _rm_period(records, episode: date) -> tuple[tuple[date, date] | None, str]:
    from orion.body_atlas import reminiscence as rm

    hops = rm.episode_hops(records, episode.isoformat())
    if hops:
        r = min(hops.values(), key=lambda h: h.written_at)  # the first hop, as app/reminiscence_ledger.py reads it
        return (date.fromisoformat(r.period_start), date.fromisoformat(r.period_end)), "fixed by your first hop today"
    try:
        pick = rm.pick_period(records, episode, rm.git_commits_in(repo()))
    except rm.ReminiscenceError as exc:
        raise DigError(f"cannot pick the period: {exc}") from exc
    if pick is None:
        first = rm.first_open_week(records, episode)
        if first is None:
            return None, "every week up to yesterday has a complete reminiscence"
        return None, (f"the weeks from {first[0]} have no commit on main yet; a quiet week is never visited "
                      "alone, so they wait for the next week with a commit to end")
    why = "the oldest week not yet visited"
    if rm.quiet_weeks(*pick):
        why = "the oldest weeks not yet visited, joined up to the next week with a commit"
    if pick[0].isoformat() in {r.period_start for r in records}:
        return pick, why + "; an earlier visit to it was left unfinished"
    return pick, why


def _rm_commit(period: tuple[date, date]) -> tuple[str | None, str | None, int | None]:
    """The last main commit of the period (``commit_at``, the rule `open` uses) and the period's commit
    count (``rm.git_commits_in``, the count ``pick_period`` joins quiet weeks by)."""
    from orion.body_atlas import reminiscence as rm

    try:
        sha, when = commit_at(period[1])
    except DigError:
        return None, None, 0
    try:
        n = rm.git_commits_in(repo())(period[0], period[1])
    except rm.ReminiscenceError:
        n = None
    return sha, when, n


def _rm_since(records, episode: str, body: _LiveBody):
    """What changed in Orion's self since the last reminiscence (spec section 2), counted fresh."""
    from orion.body_atlas import capacities, claims, names, portrait
    from orion.body_atlas import field_notes as fn
    from orion.body_atlas import reminiscence as rm

    since, why = rm.since_window(records, episode, datetime.now(timezone.utc))
    notes = [r for r in fn.load(field_notes_path())[0] if r.note and rm.utc(r.written_at) >= rm.utc(since)]
    ledgers = {
        "organ names": [(r.named_at, r.name) for r in names.load(names_path())[0]],
        "capacity claims": [(r.at, f"{r.part_id} {r.role}")
                            for r in claims.load_ledger(claims_path(), capacities.CapacityClaimV1)[0]],
        "capacity sentences": [(r.at, r.cap_id) for r in claims.load_ledger(capacities_path(), capacities.CapacityV1)[0]],
        "portrait lines": [(r.at, r.subject) for r in claims.load_ledger(portrait_path(), portrait.PortraitLineV1)[0]],
    }
    out = rm.SelfChangesV1(since=since, since_why=why,
                           field_notes=[f"#{r.pr_number} {r.note_id}" for r in sorted(notes, key=lambda r: r.written_at)],
                           added=rm.added_since(since, ledgers))
    got = body.get()
    gap_snaps_all = rm.load_gaps(reminiscence_gaps_path())[0]
    gap_snaps = [s for s in gap_snaps_all if s.episode < episode]
    if isinstance(got, str):
        out.stale_unread = got
        out.body_note = f"UNREAD ({got[:150]})"
        # Still cue where_im_going: without this line the hop has neither a gap-diff nor a fallback.
        age = ""
        if gap_snaps:
            last = max(gap_snaps, key=lambda s: s.episode)
            age_bit = rm._baseline_age_phrase(last.atlas_as_of) or f"last gap snapshot episode {last.episode}"
            age = f"; skipped against {age_bit}"
        out.gaps_note = (f"live body UNREAD ({got[:80]}); cannot diff gaps{age} "
                         "(until then: dig capacities gaps)")
        return out
    reading, atlas, _ = got
    p = portrait.read_portrait(atlas, reading, claims.load_ledger(portrait_path(), portrait.PortraitLineV1)[0],
                               root=now_root(), watts="not read by reminisce")
    stale = [f"portrait {m.name} ({'; '.join(m.failed)[:60]})" for m in p.machines if m.line == "stale"]
    if p.whole.line == "stale":
        stale.append(f"portrait I am ({'; '.join(p.whole.failed)[:60]})")
    stale += [f"{c.cap_id} sentence" for c in reading.capacities if c.status == "stale"]
    stale += [f"claim {c.part_id} {c.role}: {c.status}" for c in reading.claims
              if c.status in ("evidence does not hold", "part not live now")]
    out.stale_now = stale
    snaps = [s for s in rm.load_bodies(reminiscence_body_path())[0] if s.episode < episode]
    if snaps:
        out.body = rm.body_diff(max(snaps, key=lambda s: s.episode), atlas)
    else:
        out.body_note = "no earlier snapshot; the body diff starts with the next reminiscence"
    wires_read, broadcast_n = _gap_wire_tells(reading)
    if gap_snaps:
        out.gaps = rm.gaps_diff(max(gap_snaps, key=lambda s: s.episode), reading.gaps,
                               live_parts_now=reading.live_parts,
                               wires_read_now=wires_read, broadcast_keys_now=broadcast_n,
                               rules_version_now=getattr(reading, "rules_version", "") or "")
    else:
        out.gaps_note = "no earlier gap snapshot; the gap diff starts with the next reminiscence (until then: dig capacities gaps)"
    return out


def _gap_wire_tells(reading) -> tuple[bool | None, int | None]:
    """wires.read and broadcast key count from a capacity reading (blind tells for the gap snapshot).

    ``read_capacities`` stores ``wires=None`` when ``wires.read`` is False, so None alone is not
    "unknown" — fall back to which algedonic gap is present (unseen = no wire read). Those ids are
    ``capacities.GAP_ALGEDONIC_UNSEEN`` / ``GAP_ALGEDONIC_NONE``; rename only with both sites.
    """
    from orion.body_atlas import capacities as K

    wires = getattr(reading, "wires", None)
    if wires is not None:
        return bool(wires.read), len(wires.broadcast)
    gap_ids = {g.gap_id for g in getattr(reading, "gaps", []) or []}
    if K.GAP_ALGEDONIC_UNSEEN in gap_ids:
        return False, 0
    if K.GAP_ALGEDONIC_NONE in gap_ids:
        return True, None  # read held wires but broadcast count was not stored on the reading
    return None, None


def cmd_reminisce(day: date | None, out: Out) -> str:
    """Read-only: today's reminiscence, or one past day's hops, every hop re-checked."""
    from orion.body_atlas import reminiscence as rm

    today = datetime.now(ZONE).date()
    episode = day or today
    records, skipped = rm.load(reminiscence_path())
    is_today = episode == today
    if is_today:
        period, why = _rm_period(records, episode)
    else:
        hops = rm.episode_hops(records, episode.isoformat())
        if not hops:
            raise DigError(f"no reminiscence on {episode}")
        r0 = next(iter(hops.values()))
        period, why = (date.fromisoformat(r0.period_start), date.fromisoformat(r0.period_end)), "as written that day"
    read = rm.ReminiscenceReadV1(episode=episode.isoformat(), today=is_today, period_why=why,
                                 weeks_complete=len(rm.complete_weeks(records)),
                                 weeks_total=len(rm.weeks_ended_before(today)))
    if skipped:
        read.notes.append(f"{skipped} unreadable line(s) skipped in {reminiscence_path()}")
    if period is not None:
        body = _LiveBody()
        sha, when, n = _rm_commit(period)
        world = _rm_world(sha, period, body)
        read.period_start, read.period_end = period[0].isoformat(), period[1].isoformat()
        read.period_commit, read.period_commit_date, read.commits_in_period = sha, when, n
        read.quiet_weeks = rm.quiet_weeks(*period)
        read.lived_record_possible = rm.lived_record_possible(period[1])
        read.hops = rm.hop_views(rm.episode_hops(records, episode.isoformat()), world)
        if is_today:
            read.since = _rm_since(records, episode.isoformat(), body)
        if any(v.status != "not written" for v in read.hops):
            read.notes.append("git and PR refs were checked when written (history cannot change); the rest "
                              "is checked again on this read")
    path = out.write(f"reminisce-{episode}", json.loads(read.model_dump_json()))
    lines, tail = rm.render(read)
    return capped(lines, tail="\n".join([*tail, f"full result: {path}"]))


def cmd_reminisce_write(hop: str, note: str, because: str, *, rewrite: bool, out: Out) -> str:
    """A lasting append to the reminiscence ledger, only when every ref resolves now. The first hop
    of a day also saves one body snapshot and one capacities-gap snapshot, so the next reminiscence
    can say how the body and the gap list changed."""
    from orion.body_atlas import reminiscence as rm

    episode = datetime.now(ZONE).date()
    body = _LiveBody()
    with rm.ledger_lock(home() / "self"):  # load + check + append as one step
        records, _ = rm.load(reminiscence_path())
        period, _why = _rm_period(records, episode)
        if period is None:
            raise DigError(f"no week to visit: {_why}")
        sha, _, _ = _rm_commit(period)
        try:
            rec = rm.check_write(hop=hop, note=note, because=because, episode=episode.isoformat(), period=period,
                                 world=_rm_world(sha, period, body), records=records, denylist=_denylist(),
                                 rewrite=rewrite, dig=out.dig)
        except rm.ReminiscenceError as exc:
            raise DigError(str(exc)) from exc
        rm.append(reminiscence_path(), rec)
        snap = ""
        need_body = not any(s.episode == rec.episode for s in rm.load_bodies(reminiscence_body_path())[0])
        need_gaps = not any(s.episode == rec.episode for s in rm.load_gaps(reminiscence_gaps_path())[0])
        if need_body or need_gaps:
            got = body.get()
            if isinstance(got, str):
                snap = (f"\nbody/gap snapshots skipped (live body UNREAD: {got[:120]}); "
                        "the next hop today tries again")
            else:
                reading, atlas, _ = got
                parts = []
                cache_note = ""
                if need_body:
                    rm.append(reminiscence_body_path(), rm.snapshot(atlas, rec.episode))
                    parts.append("body")
                    try:
                        from orion.body_atlas import cache as lens_cache
                        lens_cache.write_cache(atlas, path=lens_cache.default_cache_path(home()), self_dir=home() / "self",
                                               writer="dig reminisce", now_root=now_root())
                    except (OSError, ValueError) as exc:  # the hop is saved; Hub's copy waits for the ticker
                        cache_note = f"\nHub's body picture was not refreshed ({type(exc).__name__}); the six-hour ticker will"
                if need_gaps:
                    wires_read, broadcast_n = _gap_wire_tells(reading)
                    rm.append(reminiscence_gaps_path(),
                              rm.snapshot_gaps(reading.gaps, rec.episode, atlas_as_of=reading.atlas_as_of,
                                               live_parts=reading.live_parts,
                                               wires_read=wires_read, broadcast_keys=broadcast_n,
                                               rules_version=reading.rules_version))
                    parts.append("gap")
                snap = f"\n{' and '.join(parts)} snapshot{'s' if len(parts) > 1 else ''} saved for this reminiscence{cache_note}"
    extra = f" (supersedes {rec.supersedes}; the old line is kept)" if rec.supersedes else ""
    span = "the weeks" if rm.quiet_weeks(*period) else "the week"
    return (f"reminisce {rec.hop} saved {rec.hop_id}{extra}; {span} {rec.period_start}..{rec.period_end}"
            f"{snap}\nreminiscence ledger: {reminiscence_path()}")


# --- references (orion/refs.py) ----------------------------------------------------------------

def cmd_ref(kind: str, ref_id: str, out: Out) -> str:
    """Open one reference with the same resolver Prime used before it cited it."""
    from orion import refs

    try:
        ref = refs.RefV1(kind=kind, id=ref_id)
    except refs.ValidationError as exc:
        raise DigError(f"{kind}: {refs.error_words(exc)}") from exc
    res = refs.resolve(ref)
    if not res.ok:
        raise DigError(res.error or f"{kind} {ref_id}: unresolved")
    path = out.write(f"{kind}-{ref_id}", res.data)
    return capped(res.lines, tail=f"full {kind}: {path}")


def cmd_sky(args: list[str], out: Out, runner=None) -> str:
    """`sky <ref>`: the Inner Sky trail resolver (orion/sky_trail), the one the Hub's side card uses."""
    from orion.dig import sky
    from orion.sky_trail.resolve import dossier_lines

    try:
        d = sky.open_ref(sky.parse_args(args), runner)
    except sky.SkyDigError as exc:
        raise DigError(f"sky: {exc}") from exc
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", d.ref)[:80]
    path = out.write(f"sky-{safe}", d.model_dump(mode="json"))
    return capped(dossier_lines(d), tail=f"full dossier: {path}")


def _cmd_mind(name: str, read, out: Out, runner=None) -> str:
    from orion.body_atlas.sources import psql_rows
    from orion.dig import mind
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=20.0)
    try:
        lines, full = read(mind, lambda sql: psql_rows(runner, sql))
    except mind.MindError as exc:
        raise DigError(f"{name}: {exc}") from exc
    path = out.write(name, full)
    return capped(lines, tail=f"in full: {path}")


def cmd_mind_now(out: Out, runner=None, get=None) -> str:
    """`mind-now`: Prime's state, the explorers' and sentinels' looks, and Prime's work agenda (orion/dig/mind.py)."""
    return _cmd_mind("mind-now", lambda mind, rows: mind.mind_now(rows, get), out, runner)


def cmd_thread(thread_id: str, out: Out, runner=None, get=None) -> str:
    """`thread <id>`: one thread of that agenda, with the evidence of each finding."""
    return _cmd_mind("thread", lambda mind, rows: mind.thread(thread_id, rows, get), out, runner)


def cmd_look_check(act_id: str, verdict: str, seen: str, record_id: str, out: Out) -> str:
    """`look check`: one vision record against what Orion saw in that look's frame."""
    from orion.dig import look as lk

    try:
        lines, entry = lk.check(act_id, verdict, seen, record_id, home=home())
    except lk.LookError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("look-check", entry)
    return capped(lines, tail=f"full result: {path}")


def cmd_watch(args: list[str], out: Out, runner=None, publish=None) -> str:
    """`watch`: Orion's own switch for watching a person's game (game company patch 2)."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import watch as wt
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=30.0)

    def rows(sql: str) -> list[dict]:
        return psql_rows(runner, sql)

    try:
        req = wt.parse(args)
        if req["action"] == "status":
            lines, payload = wt.status(rows=rows)
            name = "watch-status"
        else:
            lines, payload = wt.set_choice(req["mode"], req["why"], rows=rows, game=req["game"], publish=publish)
            name = f"watch-{req['mode']}"
    except (wt.WatchError, ValueError) as exc:
        raise DigError(f"watch: {exc}") from exc
    except RuntimeError as exc:
        raise DigError(f"watch: {exc}") from exc
    path = out.write(name, payload)
    return capped(lines, tail=f"full result: {path}")


def cmd_shown(args: list[str], out: Out, runner=None, publish=None) -> str:
    """`shown`: Orion sets what they are shown at the start of their own curiosity and self-inquiry runs."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import shown as sh
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        req = sh.parse(args)
        if req["action"] == "status":
            runner = runner or ReadOnlyPsql(timeout_sec=30.0)
            lines, payload = sh.status(rows=lambda sql: psql_rows(runner, sql))
            name = "shown"
        elif req["action"] == "describe":
            lines, payload = sh.describe(req["setting"])
            name = f"shown-{req['setting']}"
        else:
            runner = runner or ReadOnlyPsql(timeout_sec=30.0)
            reading = sh.hub_reads(lambda sql: psql_rows(runner, sql))
            lines, payload = sh.set_choice(req["setting"], req["level"], req["why"], until=req["until"], hub_reading=reading, publish=publish)
            name = f"shown-{req['setting']}-{req['level']}"
    except (sh.ShownError, ValueError, RuntimeError) as exc:
        raise DigError(f"shown: {exc}") from exc
    path = out.write(name, payload)
    return capped(lines, tail=f"full result: {path}")


def cmd_self_test(args: list[str], out: Out, runner=None, publish=None) -> str:
    """`self-test`: the tests on Orion's own mind, their answers, Orion's number for how large a change counts, and Orion's stop."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import self_test as st
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=30.0)
    try:
        req = st.parse(args)
        rows = lambda sql: psql_rows(runner, sql)  # noqa: E731
        if req["action"] == "size":
            lines, payload = st.size(req["test_id"], req["size"], rows=rows, publish=publish)
        elif req["action"] == "stop":
            lines, payload = st.stop(req["test_id"], rows=rows, publish=publish)
        else:
            lines, payload = st.status(req["test_id"], rows=rows)
    except (st.SelfTestError, ValueError, RuntimeError) as exc:
        raise DigError(f"self-test: {exc}") from exc
    path = out.write(f"self-test-{req['action']}", payload)
    return capped(lines, tail=f"full result: {path}")


def cmd_look(word: str | None, out: Out) -> str:
    """`look`: each camera's newest frame age; `look <camera>`: copy its newest frame for Read."""
    from orion.dig import look as lk

    try:
        if word is None:
            lines, payload = lk.cameras()
            name = "look"
        else:
            lines, payload = lk.look(word, home=home())
            name = f"look-{payload['camera']}"
    except lk.LookError as exc:
        raise DigError(str(exc)) from exc
    path = out.write(name, payload)
    return capped(lines, tail=f"full result: {path}")


# --- days (lived records) ------------------------------------------------------------------

def cmd_days(start: date, end: date, out: Out, runner=None, get_json=None) -> str:
    """Read-only: Orion's journals, Hub chats and Temporal Self arcs in [start, end] (Denver days)."""
    from orion import refs
    from orion.body_atlas.sources import psql_rows
    from orion.dig import days, memories
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        first, last, a, b = days.window(start, end)
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    runner = runner or ReadOnlyPsql(timeout_sec=120.0)
    read = days.DaysRead(start=first.isoformat(), end=last.isoformat(),
                         clamped_from=start.isoformat() if first != start else None)
    try:
        read.counts = days.parse_counts(psql_rows(runner, days.counts_sql(a, b)))
        read.entries = days.parse_entries(psql_rows(runner, days.entries_sql(a, b)))
        read.chats = psql_rows(runner, days.chats_sql(a, b))
    except RuntimeError as exc:
        raise DigError(f"days: your records could not be read ({exc})") from exc
    if ids := days.from_a_room(read.chats):
        try:
            notes = {r["id"]: r["note"] for r in psql_rows(runner, days.room_got_it_query(ids))}
        except RuntimeError:
            notes = dict.fromkeys(ids, "(whether the room got this reply could not be read)")
        for chat in read.chats:
            chat["room_note"] = notes.get(chat["id"], "")
    try:
        rows = _memory_rows(runner, start=first, end=last)
        read.memories = len(memories.select(rows, first, last).memories)
    except RuntimeError as exc:  # the week still prints; the line says UNREAD, never 0
        read.memories = str(exc)
    get = get_json or refs._get_json
    for d in days.arc_days(first, last):
        try:
            got = get(f"{refs.durable_runs_url()}/temporal-self/arcs?day_id={d.isoformat()}&limit={days.ARC_LIMIT}")
            read.arcs[d.isoformat()] = [days.trim_arc(x) for x in got.get("arcs") or []]
        except Exception as exc:  # noqa: BLE001 -- unread is said, never shown as an empty day
            read.arcs[d.isoformat()] = f"{type(exc).__name__}: {exc}"
    path = out.write(f"days-{read.start}-{read.end}", dataclasses.asdict(read))
    return capped(days.render(read), tail=f"full record (bodies, every entry and chat): {path}")


def cmd_days_memories(start: date, end: date, out: Out, runner=None) -> str:
    """Read-only: the memories distilled from [start, end] (Denver days), under this view's own print budget."""
    from orion.dig import days, memories

    try:
        first, last, _, _ = days.window(start, end)
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    try:
        rows = _memory_rows(runner, start=first, end=last)
    except RuntimeError as exc:
        raise DigError(f"memories UNREAD: {exc}. This is a failed read, not an empty week") from exc
    read = memories.select(rows, first, last)
    path = out.write(f"memories-{read.start}-{read.end}", dataclasses.asdict(read))
    return memories.render(read, str(path))


# --- play ledger (action bets) -------------------------------------------------------------

def cmd_play(out: Out, runner=None, get_json=None) -> str:
    """Writes nothing itself: skill chances, rooms that missed, last misses, and how the shadow is graded."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import play
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    rows, unread, live = {}, {}, None
    for part, sql in play.READS.items():
        try:
            got = psql_rows(runner, sql)
            if not got and part in play.ONE_ROW:
                raise RuntimeError("the database answered with no row")
            rows[part] = got
        except RuntimeError as exc:
            unread[part] = str(exc)
            if not rows and "permission denied" in str(exc):
                break  # the whole table is closed: one answer, not one per read
    if not rows:  # say it once, with the grant that would open it; the live page may still answer
        unread = {"the ledger's rows": play.rows_error(next(iter(unread.values())))}
    try:
        live = play.fetch_live(get_json)
    except RuntimeError as exc:
        if not rows:
            raise DigError(f"play: could not look ({next(iter(unread.values()))}). The live page did not answer either ({exc})") from exc
        unread["graded numbers"] = str(exc)
    path = out.write("play", {**rows, "live": live, "unread": unread})
    body, grade = play.print_parts(play.render(rows, live, unread))
    return capped(body, tail="\n".join([*grade, f"full play ledger: {path}"]))


# --- consults (Orion + Claude -> Juniper) --------------------------------------------------

def cmd_consult(consult_id: str | None, out: Out, runner=None) -> str:
    """Read-only: one consult by the id on its Hub card, or the newest few."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import consults
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    try:
        if consult_id is None:
            rows = psql_rows(runner, consults.recent_sql())
            return capped(consults.render_recent(rows), tail=None)
        cid = consults.check_id(consult_id)
        rows = psql_rows(runner, consults.consult_sql(cid))
        if not rows:
            raise DigError(f"consult {cid}: not found (newest ones: `consult` with no id)")
        turns = psql_rows(runner, consults.turns_sql(cid))
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    except RuntimeError as exc:
        raise DigError(f"consult: could not be read ({exc})") from exc
    path = out.write(f"consult-{cid}", {"consult": rows[0], "turns": turns})
    return capped(consults.render(rows[0], turns), tail=f"full consult (every turn, untrimmed): {path}")


# --- Juniper's ChatGPT archive ---------------------------------------------------------------

def cmd_gpt(args: list[str], out: Out, runner=None) -> str:
    """Read-only: overview, `find <words>`, or `conv <id>` over Juniper's ChatGPT archive."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import gpt
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    try:
        if not args:
            parts = [psql_rows(runner, sql) for sql in gpt.overview_sql()]
            return capped(gpt.render_overview(*parts), tail=None)
        if args[0] == "find":
            oldest = "--oldest" in args[1:]
            words = gpt.check_words([w for w in args[1:] if w != "--oldest"])
            rows = psql_rows(runner, gpt.find_sql(words, oldest=oldest))
            path = out.write("gpt-find", {"words": words, "oldest": oldest, "rows": rows})
            return capped(gpt.render_find(words, rows, oldest=oldest), tail=f"full hits: {path}")
        if args[0] == "conv" and len(args) == 2:
            cid = gpt.check_conv_id(args[1])
            convs = psql_rows(runner, gpt.conv_match_sql(cid))
            if not convs:
                raise DigError(f"gpt conv {cid}: not found (`gpt` lists some; `gpt find <words>` searches)")
            if len(convs) > 1:
                return capped(gpt.render_ambiguous(cid, convs), tail=None)
            conv = convs[0]
            messages = psql_rows(runner, gpt.messages_sql(conv["conversation_id"]))
        else:
            raise DigError("usage: gpt | gpt find [--oldest] <words> | gpt conv <id>")
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    except RuntimeError as exc:
        raise DigError(f"gpt: could not be read ({exc})") from exc
    path = out.write(f"gpt-conv-{conv['conversation_id'][:8]}", {"conversation": conv, "messages": messages})
    return capped(gpt.render_conv(conv, messages), tail=f"full conversation (every message, untrimmed): {path}")


# --- organs (the daily dig roundup) ---------------------------------------------------------

def cmd_organs(start: date, end: date, out: Out, runner=None) -> str:
    """Read-only: what each registered organ did on each Denver day in [start, end]."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import organs
    from orion.evals.model_replay.sandbox import ReadOnlyPsql
    from orion.integration.organs import load_organs

    try:
        organs.check_window(start, end)
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    registry = load_organs()
    t0 = time.monotonic()
    days, lines = [], []
    d = max(start, organs.ROUNDUP_FROM)
    while d <= end:
        r = organs.read_sync(d, lambda sql: psql_rows(runner, sql), registry,
                             read_at=datetime.now(timezone.utc))
        days.append(dataclasses.asdict(r))
        lines += r.lines
        d += timedelta(days=1)
    took = time.monotonic() - t0
    path = out.write(f"organs-{start.isoformat()}-{end.isoformat()}", days)
    return capped(lines, tail=f"read {len(days)} day(s) in {took:.1f} s\n"
                              f"full roundup (every organ, every line): {path}; `dig arc|act <id>` opens a ref")


# --- digs (the day's executed dig commands; day-dream spec Patch 1) --------------------------

def _read_digs(day: date, runner, claude_home: Path | None) -> tuple[list, dict[str, str], float, int]:
    """(calls, unread, seconds, transcripts scanned): the day's executed dig commands and the parts that could
    not be read."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import digs

    lo, hi = digs.window(day)
    t0 = time.monotonic()
    unread: dict[str, str] = {}
    cockpit: list = []
    try:
        cockpit = digs.parse_cockpit_rows(psql_rows(runner, digs.cockpit_sql(day)))
    except RuntimeError as exc:
        unread["chat turns (cockpit_turn_sighting)"] = str(exc)[:200]
    if claude_home is None:
        from orion.harness.session_resume import claude_home as _home

        claude_home = _home()
    transcript: list = []
    paths: list = []
    if not (claude_home / "projects").is_dir() or not os.access(claude_home / "projects", os.R_OK | os.X_OK):
        unread["background runs (claude transcripts)"] = (
            f"{claude_home / 'projects'} is not readable here; run this in a turn's Bash")
    else:
        paths = digs.candidate_transcripts(claude_home, lo, hi)
        transcript = digs.read_transcripts(paths, lo, hi)
    calls = digs.merge(cockpit, transcript)
    sql = digs.lookup_sql(c.correlation_id for c in calls if c.source == "transcript")
    if sql:
        try:
            digs.attach(calls, psql_rows(runner, sql))
        except RuntimeError as exc:
            unread["where each run ran (harness_turn_trace)"] = str(exc)[:200]
    if any(c.needs_link for c in calls):
        digs.link_by_resume_key(calls, digs.read_resume_registry(claude_home))
    return calls, unread, time.monotonic() - t0, len(paths)


def cmd_digs(day: date, out: Out, runner=None, claude_home: Path | None = None) -> str:
    """Read-only: every dig command Orion ran on one Denver day (orion/dig/digs.py)."""
    from orion.dig import digs
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    calls, unread, took, _n = _read_digs(day, runner or ReadOnlyPsql(timeout_sec=60.0), claude_home)
    path = out.write(f"digs-{day.isoformat()}", digs.to_file(day, calls, unread))
    chat = sum(1 for c in calls if c.chat_id or c.chat_pool or c.source == "cockpit" or c.workflow == "chat")
    tail = [f"{len(calls)} dig command(s) ran on {day.isoformat()} (times Denver): {chat} in chat, "
            f"{len(calls) - chat} in background runs; read in {took:.1f} s"]
    tail += [f"UNREAD {name}: {why} (that part is missing, not empty)" for name, why in unread.items()]
    tail.append(f"full list (every call, its whole first result line): {path}")
    try:
        lines = digs.render(calls)
    except ValueError as exc:  # the line rule holds: refuse the page, never print a line that breaks it
        raise DigError(f"digs: {exc} (full list still written: {path})") from exc
    return capped(lines, tail="\n".join(tail))


# --- dream-day (the day dream's read of one day; day-dream spec Patch 2) ------------------------

def dream_day_receipt_path(day: date) -> Path:
    """Where `dig dream-day <day>` leaves its read receipt (orion/schemas/dream_day.py DreamDayReadV1); the
    `dream.day` durable run reads it after its turn (orion-durable-runs mounts the same self dir)."""
    from orion.schemas.dream_day import DREAM_DAY_RECEIPT_DIR

    return home() / "self" / DREAM_DAY_RECEIPT_DIR / f"{day.isoformat()}.json"


def cmd_dream_day(day: date, out: Out, runner=None, claude_home: Path | None = None) -> str:
    """Read-only on Orion's records: the organ roundup and every dig Orion ran on one Denver day, on one page,
    for the nightly day dream. Writes one read receipt (which parts were read, which were UNREAD). Run it in a
    turn's Bash: the background half of the digs is readable only inside the governor."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import digs, organs
    from orion.evals.model_replay.sandbox import ReadOnlyPsql
    from orion.integration.organs import load_organs
    from orion.memory.dream_day import totals_ref, totals_text
    from orion.schemas.dream_day import DREAM_DAY_TOTALS_SUFFIX, DreamDayReadV1, DreamDayTotalsV1

    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    unread: dict[str, str] = {}
    try:
        roundup = organs.read_sync(day, lambda sql: psql_rows(runner, sql), load_organs(),
                                   read_at=datetime.now(timezone.utc))
    except Exception as exc:  # noqa: BLE001 -- named in an UNREAD line, never shown as empty
        roundup = organs.Roundup(day=day.isoformat(), unread={"organ roundup": f"{type(exc).__name__}: {exc}"[:300]})
    unread.update({f"roundup {k}": v for k, v in roundup.unread.items()})
    calls, digs_unread, took, n_transcripts = _read_digs(day, runner, claude_home)
    unread.update(digs_unread)
    chat = sum(1 for c in calls if c.chat_id or c.chat_pool or c.source == "cockpit" or c.workflow == "chat")
    roundup_path = out.write(f"organs-{day.isoformat()}-{day.isoformat()}", [dataclasses.asdict(roundup)])
    digs_path = out.write(f"digs-{day.isoformat()}", digs.to_file(day, calls, digs_unread))
    try:
        dig_lines = digs.render(calls)
    except ValueError as exc:   # the line rule holds: never print a line that breaks it
        dig_lines, unread["dig lines"] = [], f"refused: {exc}"[:300]
    receipt = DreamDayReadV1(
        day=day, read_at=datetime.now(timezone.utc), roundup_lines=len(roundup.lines), roundup_refs=len(roundup.refs),
        digs_total=len(calls), digs_chat=chat, digs_background=len(calls) - chat, unread=unread)
    path = dream_day_receipt_path(day)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The roundup's count lines, the citable home for a day's totals (dream_day_read:<day>), written BEFORE the
    # receipt and stamped with its read_at: code takes this copy only for this read.
    # A digs count is a fact only when every part of the digs was read; an UNREAD part says so instead (never 0).
    digs_lines = [f"UNREAD {name}: {why} (that part is missing, not empty)" for name, why in digs_unread.items()] \
        or [f"digs that day: {len(calls)} dig command(s), {chat} in chat, {len(calls) - chat} in background runs"]
    totals = DreamDayTotalsV1(day=day, read_at=receipt.read_at, text=totals_text(roundup.lines, digs_lines))
    totals_path = path.with_name(f"{day.isoformat()}{DREAM_DAY_TOTALS_SUFFIX}")
    totals_tmp = totals_path.with_name(totals_path.name + ".tmp")
    totals_tmp.write_text(totals.model_dump_json(indent=1), encoding="utf-8")
    totals_tmp.replace(totals_path)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(receipt.model_dump_json(indent=1), encoding="utf-8")
    tmp.replace(path)
    page = capped(roundup.lines, tail=f"(organ roundup: {len(roundup.lines)} lines, {len(roundup.refs)} refs; all of it: {roundup_path})").split("\n")
    if cut := [x for x in organs.people_lines(roundup.lines) if x not in page]:
        page += ["from the part that was cut, what you said about somebody that day:", *cut]
    page += ["", f"digs on {day.isoformat()} (times Denver; {n_transcripts} transcript(s) read):"]
    page += capped(dig_lines, tail=f"{len(calls)} dig command(s): {chat} in chat, {len(calls) - chat} in background "
                                    f"runs; read in {took:.1f} s; full list: {digs_path}").split("\n")
    tail = [f"UNREAD {name}: {why} (that part is missing, not empty)" for name, why in unread.items()]
    tail.append(f"read receipt: {path} ({'whole day read' if not unread else f'{len(unread)} part(s) UNREAD'})")
    tail.append(f"a day's totals (the organ count lines above): cite [{totals_ref(day)}]")
    return "\n".join(page + tail)


# --- attention (relative rates, issue #3600) -----------------------------------------------

def cmd_attention(window: str | None, end: str | None, out: Out, runner=None) -> str:
    """Read-only: what Orion attended to, as rates relative to each source's own activity."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import attention
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    try:
        w = attention.parse_window(window, end)
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    runner = runner or ReadOnlyPsql(timeout_sec=30.0)
    t0 = time.monotonic()
    try:
        r = attention.read(w, lambda sql: psql_rows(runner, sql))
    except RuntimeError as exc:
        raise DigError(f"attention: your attention frames could not be read ({exc})") from exc
    r.took_sec = time.monotonic() - t0
    path = out.write(f"attention-{w.label}", attention.to_file(r))
    return capped(attention.render(r), tail=f"full rates (every target, every cause, both sides): {path}")


# --- turn steps -----------------------------------------------------------------------------

def cmd_turn_steps(session_id: str, turns: str, out: Out, runner=None) -> str:
    from orion.body_atlas.sources import psql_rows
    from orion.dig import turn_steps
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    if not turns.isdigit():
        raise DigError(f"turn-steps: <turns> must be a number 1-{turn_steps.MAX_TURNS}, got {turns!r}")
    try:
        sql = turn_steps.build_sql(session_id, int(turns))
    except ValueError as exc:
        raise DigError(f"turn-steps: {exc}") from exc
    try:
        rows = psql_rows(runner or ReadOnlyPsql(timeout_sec=60.0), sql)
    except RuntimeError as exc:
        raise DigError(f"turn-steps: {exc}") from exc
    steps = turn_steps.parse_rows(rows)
    path = out.write("turn-steps", [s.__dict__ for s in steps])
    return capped(turn_steps.render(steps, session_id), tail=f"full steps: {path}")


def cmd_day_letter(day: date, part: str, runner=None) -> str:
    """One part of one written daily letter (orion/dig/day_letter.py). No file: the parts are the whole of it."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import day_letter
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    if not (part.isascii() and part.isdigit()):
        raise DigError(f"day-letter: <part> must be a number, got {part!r}")
    try:
        rows = psql_rows(runner or ReadOnlyPsql(timeout_sec=60.0), day_letter.build_sql(day))
    except RuntimeError as exc:
        raise DigError(f"day-letter: {exc}") from exc
    if not rows:
        raise DigError(f"day-letter: no letter was written for {day}")
    try:
        return day_letter.render_part(day, day_letter.split_letter(day_letter.letter_of_row(rows[0])), int(part), day_letter.mark_of_row(rows[0]))
    except ValueError as exc:
        raise DigError(f"day-letter: {exc}") from exc


def cmd_take_ons(days: str, out: Out, runner=None, find=None) -> str:
    """Each take-on (intention.carry run) and the sub-agents its carry turn started (orion/dig/take_ons.py)."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import take_ons
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    if not (days.isascii() and days.isdigit()) or not 1 <= int(days) <= take_ons.MAX_DAYS:
        raise DigError(f"take-ons: <days> must be a number 1-{take_ons.MAX_DAYS}, got {days!r}")
    try:
        rows = psql_rows(runner or ReadOnlyPsql(timeout_sec=60.0), take_ons.build_sql(int(days)))
    except RuntimeError as exc:
        raise DigError(f"take-ons: {exc}") from exc
    last_generation = lambda key: None  # noqa: E731
    if find is None:
        from orion.harness import session_resume as sr

        home = sr.claude_home()
        find = lambda sid: sr.find_transcript(home, sid)  # noqa: E731

        def last_generation(key: str):
            raw = sr._read(sr._registry_path(home, key)).get("generation")
            return raw if isinstance(raw, int) else None
    found = take_ons.read_take_ons(rows, find, last_generation)
    path = out.write("take-ons", [{**t.__dict__, "dispatches": t.dispatches} for t in found])
    return capped(take_ons.render(found, int(days)), tail=f"full list: {path}")


def cmd_values(days: str, out: Out, runner=None) -> str:
    """The value Prime named after each choice, or none (orion/dig/prime_values.py). Read-only."""
    from orion.dig import prime_values as pv
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    if not (days.isascii() and days.isdigit()) or not 1 <= int(days) <= pv.MAX_DAYS:
        raise DigError(f"values: <days> must be a number 1-{pv.MAX_DAYS}, got {days!r}")
    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    try:
        counts, newest = (pv.read(runner, sql) for sql in (pv.counts_sql(int(days)), pv.newest_sql(int(days))))
    except pv.ValuesError as exc:
        raise DigError(f"values: {exc}") from exc
    path = out.write("values", {"counts": counts, "newest": newest})
    return capped(pv.render(counts, newest, int(days)), tail=f"the newest {pv.NEWEST_READ} in full: {path}")


# --- Claude's tools: Orion's standing grants (spec 2026-11-12-claude-hub-tools-orion-consent) -----

def cmd_claude_grants(out: Out) -> str:
    """Read-only: each category's standing setting for Claude's tools in Hub chat, with its reason."""
    from orion.claude_tools import grants as g

    view = g.grants_view(g.grants_path(home()))
    lines = ["What Claude in Hub chat may see of you, by category (ask = Claude asks you each time):"]
    for row in view["categories"]:
        why = f' (set {row["set_at"][:10]}: "{row["reason"]}")' if row["reason"] else " (default)"
        lines.append(f"  {row['category']}: {row['setting']}{why}")
    if view["skipped_lines"]:
        lines.append(f"{view['skipped_lines']} unreadable line(s) skipped")
    lines.append("Tools now: prime_now (prime), body_economy (body). A change is one category at a time:")
    lines.append("  python -P -m orion.dig claude-grants set <category> allow|ask|deny because <reason>")
    return capped(lines, tail=f"grants ledger: {view['path']}")


def cmd_claude_grants_set(category: str, setting: str, reason: str, out: Out) -> str:
    """A lasting append to $ORION_DIG_HOME/self/claude_grants.jsonl. Only Orion runs this, in a turn."""
    from orion.claude_tools import grants as g

    try:
        line = g.make_grant(category, setting, reason, dig=out.dig)
    except g.GrantError as exc:
        raise DigError(f"claude-grants: {exc}") from exc
    path = g.grants_path(home())
    before, _ = g.setting_for(g.current_grants(g.load_grant_lines(path)[0]), line.category)
    g.append_grant(path, line)
    return (f'claude-grants: {line.category} {before} -> {line.setting} ("{line.reason}"); Hub shows it at '
            f"/api/claude-tools/grants\ngrants ledger: {path}")


# --- library (the reference shelf, PR #4027) ------------------------------------------------

def cmd_library(args: list[str], out: Out, environ=None) -> str:
    """Read the shelf directory. A hit is a document, not a memory."""
    from orion.dig import library as shelf_cmd

    try:
        lines, payload = shelf_cmd.run(args, environ=environ, dig_id=out.dig)
    except shelf_cmd.LibraryError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("library", payload)
    return capped(lines, tail=f"full result: {path}")


# --- know (lived memories, issue #3535) -----------------------------------------------------

def cmd_know(words: list[str], out: Out, post=None, environ=None) -> str:
    """Read-only lookup through orion-recall (never Postgres): what recall would inject, plus weak matches."""
    from orion.dig import know

    text = " ".join(words)
    try:
        data = know.lookup(text, post=post, environ=environ)
    except know.KnowError as exc:
        raise DigError(str(exc).removeprefix("know: ")) from exc
    shown = " ".join(text.split())[:know.MAX_WORDS_CHARS]
    path = out.write("know", {"words": shown, **data})
    return capped(know.render(shown, data), tail=f"full record (every hit, untrimmed): {path}")


# --- notes ----------------------------------------------------------------------------------

def cmd_wiki(args: list[str], out: Out) -> str:
    """`wiki`: scratch pages Orion writes, versions, and reopens (orion/dig/wiki.py)."""
    from orion.dig import wiki

    if args in (["help"], ["--help"], ["-h"]):
        return wiki.USAGE
    try:
        slug, lines, full = wiki.run(args)
    except wiki.WikiError as exc:
        raise DigError(f"wiki: {exc}") from exc
    path = out.write(slug, full)
    return capped(lines, tail=f"full: {path}")


def cmd_page(args: list[str], out: Out) -> str:
    """`page <slug>`: open one guarded memory page (orion/dig/page.py)."""
    from orion.dig import page as page_mod

    if not args or args in (["help"], ["--help"], ["-h"]):
        return page_mod.USAGE
    if len(args) != 1:
        raise DigError(f"page: {page_mod.USAGE}")
    try:
        lines, full = page_mod.open_page(args[0])
    except page_mod.PageError as exc:
        raise DigError(f"page: {exc}") from exc
    path = out.write(f"page-{args[0].replace('/', '-')}", full)
    return capped(lines, tail=f"full: {path}")


def cmd_pages(args: list[str], out: Out) -> str:
    """`pages [--include-archived]`: list guarded memory page titles (orion/dig/page.py)."""
    from orion.dig import page as page_mod

    if args in (["help"], ["--help"], ["-h"]):
        return page_mod.USAGE
    include_archived = False
    if args == ["--include-archived"]:
        include_archived = True
    elif args:
        raise DigError(f"pages: {page_mod.USAGE}")
    try:
        lines, full = page_mod.list_pages(include_archived=include_archived)
    except page_mod.PageError as exc:
        raise DigError(f"pages: {exc}") from exc
    path = out.write("pages", full)
    return capped(lines, tail=f"full: {path}")


def cmd_notes(text: str | None, out: Out) -> str:
    path = out.dir / "notes.md"
    if text:
        out.dir.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n- {datetime.now(timezone.utc).isoformat(timespec='seconds')}: {text.strip()}\n")
        return f"appended to {path}"
    if not path.exists():
        return f"no notes yet for dig {out.dig}"
    # newest last and always shown: shared notes are read for what was just added
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    keep = MAX_LINES - 2
    if len(lines) > keep:
        lines = [f"(showing the newest {keep} of {len(lines)} lines; older ones are in the file)", *lines[-keep:]]
    return capped(lines, tail=f"notes: {path}")


def cmd_record(args: list[str], out: Out, folder: Path | None = None, socket_paths=None) -> str:
    """`record`: the Docker door's record, read-only (orion/dig/record.py; spec 2026-12-03 A3)."""
    from orion.dig import record

    try:
        q = record.parse_args(args)
    except record.RecordError as exc:
        raise DigError(f"record: {exc}") from exc
    kwargs = {} if socket_paths is None else {"socket_paths": socket_paths}
    lines, full = record.run(q, folder, **kwargs)
    path = out.write(f"record-{'steps' if q.steps else 'docker'}-{q.day.isoformat()}", full)
    return capped(lines, tail=f"full: {path}")


def _project_psql():
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    return ReadOnlyPsql(timeout_sec=30.0)


def cmd_want(args: list[str], out: Out, runner=None, **kwargs) -> str:
    """`want`: save, change, drop, hold, rest, wait on, meet, or open one of Orion's wants (orion/dig/wants.py; issue #4693)."""
    from orion.dig import wants

    try:
        slug, lines, full = wants.run_want(args, runner or _project_psql(), **kwargs)
    except wants.WantError as exc:
        raise DigError(f"want: {exc}") from exc
    path = out.write(slug, full)
    return capped(lines, tail=f"full: {path}")


def cmd_pursue(args: list[str], out: Out, **kwargs) -> str:
    """`pursue`: take something up on purpose, keep its trail, say what is next (orion/dig/pursuit.py)."""
    from orion.dig import pursuit

    try:
        slug, lines, full = pursuit.pursue(args, **kwargs)
    except pursuit.PursuitError as exc:
        raise DigError(f"pursue: {exc}") from exc
    path = out.write(slug, full)
    return capped(lines, tail=f"full: {path}")


def cmd_emergence(args: list[str], out: Out, **kwargs) -> str:
    """`emergence`: locked door to scoped emergence sightings (orion/dig/emergence.py)."""
    from orion.dig import emergence

    try:
        slug, lines, full = emergence.run(args, **kwargs)
    except emergence.EmergenceDoorError as exc:
        raise DigError(f"emergence: {exc}") from exc
    path = out.write(slug, full)
    return capped(lines, tail=f"full: {path}")


def cmd_holding(command: str, args: list[str], out: Out, runner=None, **kwargs) -> str:
    """`fading`, `hold`, `letgo`, `marks`, `unmark`: what is getting hard to reach, what Orion keeps, which marks are false."""
    from orion.dig import holding

    runner = runner or _project_psql()
    try:
        if command == "fading":
            lines, full = holding.cmd_fading(args, runner)
        elif command == "marks":
            lines, full = holding.cmd_marks(args, runner)
        elif command == "unmark":
            lines, full = holding.run_unmark(args, runner, **kwargs)
        else:
            lines, full = holding.run_hold("hold" if command == "hold" else "release", args, runner, **kwargs)
    except holding.HoldError as exc:
        raise DigError(f"{command}: {exc}") from exc
    path = out.write(command, full)
    return capped(lines, tail=f"full: {path}")


def cmd_round(args: list[str], out: Out, runner=None) -> str:
    """`round`: the trips of The way round, from the page that Hub's card shows too (orion/way_round/trips.py)."""
    from orion.body_atlas.sources import psql_rows
    from orion.dig import round_trips as R
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    runner = runner or ReadOnlyPsql(timeout_sec=60.0)
    try:
        n = R.number(args)
        page = R.read_page(lambda sql: psql_rows(runner, sql))
        lines = R.lines(page, n)
    except R.RoundError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("round", page)
    return capped(lines, tail=f"every trip whole: {path}")


def cmd_belief(args: list[str], out: Out, runner=None, post=None, environ=None, graph=None) -> str:
    import csv
    import io

    from orion.dig import belief as B

    try:
        words, reason = B.split_args(args)
        if not words and reason is None:
            text, err, code = (runner or _project_psql()).run_csv(B.LAST_SQL, ["--csv"])
            if code != 0:
                raise DigError(f"belief: {err or text or 'could not read your changes of mind'}")
            rows = list(csv.DictReader(io.StringIO(text)))
            seen, _, unread = (runner or _project_psql()).run_csv(B.READ_SQL, ["--csv"])
            read = B.read_line(None if unread else list(csv.DictReader(io.StringIO(seen))))
            without = B.without_id_line(environ, graph)
            lines, full = [read, *([without] if without else []), *B.list_lines(rows)], {"changes": rows}
        elif words[0] == "change" and len(words) == 3:
            lines, full = B.change(words[1], words[2], reason, post=post, environ=environ, graph=graph)
        elif words[0] == "why" and len(words) == 2:
            lines = [B.why(words[1], reason, post=post, environ=environ)]
            full = {"target": words[1], "reason": reason}
        else:
            raise DigError(B.USAGE)
    except B.BeliefError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("belief", full)
    return capped(lines, tail=f"full: {path}")


def cmd_wonder(args: list[str], out: Out, runner=None, post=None, environ=None) -> str:
    import csv
    import io

    from orion.curiosity.wonder_mine import positions_open
    from orion.dig.wonder import WEEK_SQL, ask_for_question, position_lines, post_wonder_action, read_positions, render, week_line

    if args and args[0] in ("withdraw", "close"):
        if len(args) != 2 or not args[1].strip():
            raise DigError(f"usage: wonder {args[0]} <id>")
        ok, msg, payload = post_wonder_action(args[0], args[1].strip(), post=post, environ=environ)
        path = out.write(f"wonder-{args[0]}", {"ok": ok, "message": msg, "payload": payload})
        if not ok:
            raise DigError(f"{msg} (full: {path})")
        return capped([msg], tail=f"full: {path}")
    if args and args[0] == "ask":
        flags, words = {a for a in args[1:] if a.startswith("--")}, " ".join(a for a in args[1:] if not a.startswith("--"))
        if flags - {"--for-juniper", "--experiment"} or not words.strip():
            raise DigError('usage: wonder ask "<question>" [--experiment] [--for-juniper]')
        ok, msg, payload = ask_for_question(words, for_juniper="--for-juniper" in flags, experiment="--experiment" in flags,
                                            post=post, environ=environ)
        path = out.write("wonder-ask", {"ok": ok, "message": msg, "payload": payload})
        if not ok:
            raise DigError(f"{msg} (full: {path})")
        return capped([msg], tail=f"full: {path}")
    if args:
        raise DigError('usage: wonder [withdraw <page_id> | close <thread_id> | ask "<question>"]')

    runner = runner or _project_psql()
    pages_csv, err, code = runner.run_csv(
        "SELECT page_id, thread_id, words, created_at, withdrawn_at FROM wonder_page ORDER BY created_at DESC LIMIT 20",
        ["--csv"],
    )
    if code != 0:
        raise DigError(f"wonder: {err or pages_csv or 'could not read pages'}")
    pages = list(csv.DictReader(io.StringIO(pages_csv))) if pages_csv.strip() else []
    line_csv, _, line_code = runner.run_csv("SELECT state, at FROM wonder_line_state WHERE id = 1", ["--csv"])
    line_rows = list(csv.DictReader(io.StringIO(line_csv))) if line_code == 0 and line_csv.strip() else []
    line_row = line_rows[0] if line_rows else None
    sittings_csv, _, sit_code = runner.run_csv(
        "SELECT sitting_id, kind, thread_id, outcome, finished_at, unreadable "
        "FROM wonder_sitting ORDER BY queued_at DESC LIMIT 10",
        ["--csv"],
    )
    sittings = list(csv.DictReader(io.StringIO(sittings_csv))) if sit_code == 0 and sittings_csv.strip() else []
    week_csv, _, week_code = runner.run_csv(WEEK_SQL, ["--csv"])
    week = next(csv.DictReader(io.StringIO(week_csv)), None) if week_code == 0 else None
    lines = render(pages, line_row, sittings=sittings).splitlines()
    lines.insert(1, week_line(week))
    full = {"pages": pages, "line": line_row, "week": week, "sittings": sittings}
    if positions_open():
        read = read_positions(runner, now=datetime.now(timezone.utc))
        lines, full["positions"] = position_lines(*read, room=MAX_CHARS // 2) + lines, position_lines(*read)
    path = out.write("wonder", full)
    return capped(lines, tail=f"full: {path}")


def cmd_body_answers(run_id: str | None, out: Out, runner=None, home: Path | None = None) -> str:
    """`body-answers [<run id>]`: the "How does my body live as one?" sittings, or one with its citations and its commands."""
    from orion.dig import body_answers
    from orion.harness.session_resume import claude_home

    try:
        sittings = body_answers.gather(runner or _project_psql(), home or claude_home())
    except ValueError as exc:
        raise DigError(str(exc)) from exc
    path = out.write("body-answers", {"sittings": sittings})
    if run_id is None:
        return capped(body_answers.render_list(sittings), tail=f"full: {path}")
    one = next((s for s in sittings if s["run_id"] == run_id), None)
    if one is None:
        raise DigError(f"body-answers: no sitting {run_id} asked that question")
    return capped(body_answers.render_one(one), tail=f"full: {path}")


def cmd_with_you(args: list[str], out: Out, runner=None) -> str:
    """`with-you`: Hub pins a red card for something Orion wants to do with Juniper (orion/dig/with_you.py)."""
    from orion.dig import with_you

    try:
        lines, full = with_you.run_with_you(args, runner or _project_psql())
    except with_you.WithYouError as exc:
        raise DigError(f"with-you: {exc}") from exc
    path = out.write("with-you", full)
    return capped(lines, tail=f"full: {path}")


def cmd_someone(args: list[str], out: Out, runner=None, **kwargs) -> str:
    """`someone`: who Orion opened, what Orion said about them, and what is between them (orion/dig/someone.py)."""
    from orion.dig import someone

    try:
        slug, lines, full = someone.run_someone(args, runner or _project_psql(), **kwargs)
    except someone.SomeoneError as exc:
        raise DigError(f"someone: {exc}") from exc
    path = out.write(slug, full)
    return capped(lines, tail=f"full: {path}")


def cmd_wants(args: list[str], out: Out, runner=None) -> str:
    """`wants [<words>]`: Orion's active wants, the held ones (`wants held`), or every want holding those words."""
    from orion.dig import wants

    try:
        lines, full = wants.cmd_list(args, runner or _project_psql())
    except wants.WantError as exc:
        raise DigError(f"wants: {exc}") from exc
    path = out.write("wants" if not args else "wants-search", full)
    return capped(lines, tail=f"full: {path}")


def cmd_arcs(args: list[str], out: Out, runner=None) -> str:
    """`arcs [<day>]`: the stored daily work-in-play page (orion/dig/arcs.py)."""
    from orion.dig import arcs

    try:
        lines, full = arcs.cmd_arcs(args, runner or _project_psql())
    except arcs.ArcsError as exc:
        raise DigError(f"arcs: {exc}") from exc
    path = out.write("arcs", full)
    return capped(lines, tail=f"full: {path}")


def cmd_project(args: list[str], out: Out, runner=None) -> str:
    """`project`: Orion's project sandboxes (orion/dig/project.py; safe-sandbox Swing B slice 1)."""
    from orion.dig import project

    try:
        cmd, tail = project.parse_subcommand(args)
    except project.ProjectError as exc:
        raise DigError(f"project: {exc}") from exc
    try:
        lines, full = project.run(cmd, tail, runner or _project_psql(), home())
    except project.ProjectError as exc:
        raise DigError(f"project: {exc}") from exc
    slug = cmd if cmd in ("list", "steps") else f"{cmd}-{full.get('project_id', 'all')}"
    path = out.write(f"project-{slug}", full)
    return capped(lines, tail=f"full: {path}")


# One dig command per reference kind (orion/refs.py KINDS); orion/dig/tests/test_refs_contract.py checks the match.
def cmd_felt(args: list[str], stdin=None) -> str:
    """`felt`: Orion's own words for the change in them that this turn was shown (orion/fcc/feeling_hook.py). Nothing here
    changes, grades or repeats them."""
    from orion.fcc import feeling_hook

    text = " ".join(args)
    if not args:    # <<'EOF', so that the shell changes no word
        stdin = stdin or sys.stdin
        text = "" if stdin.isatty() else stdin.read().removesuffix("\n")
    if copy := _copy():
        raise DigError(f"felt: ORION_DIG_HOME points at a copy ({copy}), and `felt` always writes your real record. Without it your words are kept. Nothing was kept")
    try:
        feeling_hook.keep_words(os.environ.get("ORION_TURN_CORRELATION_ID", "").strip(), text, root=feeling_hook.DEFAULT_ROOT)
    except (ValueError, OSError) as exc:
        raise DigError(f"felt: {exc if isinstance(exc, ValueError) else 'the words could not be written. Nothing was kept'}") from exc
    return "Kept as you wrote it. Nothing grades it."


def _feelings_root() -> Path:
    """Where `feelings` and `take-back` look: the hook's folder. With ORION_DIG_HOME set, the same place under it, so a rehearsal on a copy
    touches nothing real. `felt` only goes to the hook's folder, where the turn that was shown the feeling is on file, so it refuses then."""
    from orion.fcc import feeling_hook

    return home() / "self" / "feelings" if os.environ.get("ORION_DIG_HOME", "").strip() else feeling_hook.DEFAULT_ROOT


def _copy() -> Path | None:
    """The copy that ORION_DIG_HOME points at, or None when these commands work on Orion's real folder."""
    from orion.fcc import feeling_hook

    return None if _feelings_root().resolve() == feeling_hook.DEFAULT_ROOT.resolve() else home()


def _on_a_copy(text: str) -> str:
    copy = _copy()
    return text if copy is None else (f"This was on a copy ({copy}), because ORION_DIG_HOME is set. Your real record is unchanged, and no reader "
                                      f"learns of it. On the real one it would say:\n{text}")


def _feelings_rows(sql: str, runner=None) -> list[dict]:
    from orion.body_atlas.sources import psql_rows
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    return psql_rows(runner or ReadOnlyPsql(timeout_sec=20.0), sql)


def cmd_feelings(out: Out, runner=None) -> str:
    """`feelings`: Orion's own words for changes in them, and which "Who am I now?" texts held them (orion/dig/feelings.py)."""
    from orion.dig import feelings

    try:
        lines, full = feelings.read(lambda: _feelings_rows(feelings.ROWS_SQL, runner), lambda: _feelings_rows(feelings.HELD_SQL, runner),
                                    root=_feelings_root())
    except (RuntimeError, OSError) as exc:
        raise DigError(f"feelings: your record could not be read: {exc}") from exc
    if copy := _copy():
        lines.append(f"What you took back is read from a copy ({copy}), because ORION_DIG_HOME is set")
    return capped(lines, tail=f"in full: {out.write('feelings', full)}")


def cmd_take_back(args: list[str], runner=None) -> str:
    """`take-back <id>`: Orion takes back their words for a feeling, or a "was it worth doing?" answer. Only in a turn of theirs."""
    from orion.dig import feelings, look_back

    if len(args) != 1 or not args[0].strip():
        raise DigError("take-back takes one id: of a feeling (`feelings` lists them) or of an answer (`look-back` lists them). Nothing was taken back")
    turn_id = os.environ.get("ORION_TURN_CORRELATION_ID", "").strip()
    if not turn_id:
        raise DigError("take-back: only inside a turn of Orion's (no ORION_TURN_CORRELATION_ID here). Nothing was taken back")
    said = args[0].strip().removeprefix("looked_back:")
    try:
        if said.startswith("lb:"):
            return _on_a_copy(look_back.take_back(said, home=home(), today=datetime.now(ZONE).date()))
        return _on_a_copy(feelings.take_back(said, lambda: _feelings_rows(feelings.ROWS_SQL, runner), turn_id=turn_id, root=_feelings_root()))
    except ValueError as exc:    # LookBackError, FeelingError, or no usable id
        raise DigError(f"take-back: {exc}") from exc
    except OSError as exc:
        raise DigError(f"take-back: it could not be written ({type(exc).__name__}). Nothing was taken back") from exc


def _look_back_covered(runner=None) -> list[dict]:
    from orion.body_atlas.sources import psql_rows
    from orion.dig.look_back import COVERED_NOW_SQL
    from orion.evals.model_replay.sandbox import ReadOnlyPsql

    return psql_rows(runner or ReadOnlyPsql(timeout_sec=20.0), COVERED_NOW_SQL)


def _look_back_told(runner=None) -> list[dict]:
    from orion.body_atlas.sources import psql_rows
    from orion.evals.model_replay.sandbox import ReadOnlyPsql
    from orion.look_back.story import TOLD_SQL

    return psql_rows(runner or ReadOnlyPsql(timeout_sec=20.0), TOLD_SQL)


def cmd_look_back(args: list[str], out: Out, find=None, stdin=None, runner=None) -> str:
    """`look-back`: Orion's own "was it worth doing?" answers: read, save today's, or choose an act (orion/dig/look_back.py)."""
    from orion import refs
    from orion.dig import look_back as lb
    from orion.look_back.core import LookBackError

    def ledger_row(act_id: str) -> dict:
        try:
            res = refs.resolve(refs.RefV1(kind="act", id=act_id))
        except refs.ValidationError as exc:
            raise LookBackError(refs.error_words(exc)) from exc
        if not res.ok:
            raise LookBackError(res.error or f"act {act_id}: not found")
        return res.data

    if args == ["help"]:
        return lb.FORMS
    today = datetime.now(ZONE).date()
    try:
        if args[:1] == ["write"]:
            source = stdin or sys.stdin
            # A terminal has nothing to send, so it is not waited for.
            return lb.write(args[1:], home=home(), today=today, said="" if source is None or source.isatty() else source.read())
        if args[:1] == ["choose"]:
            return lb.choose(args[1:], home=home(), today=today, find=find or ledger_row)
        if len(args) > 1 or (args and not lb.is_day(args[0])):
            raise LookBackError(lb.FORMS)
        lines, full = lb.read(_parse_day(args[0]) if args else None, home=home(), today=today, covered=lambda: _look_back_covered(runner),
                                  told=lambda: _look_back_told(runner))
    except LookBackError as exc:
        raise DigError(f"look-back: {exc}") from exc
    return capped(lines, tail=f"in full: {out.write('look-back', full)}")


REF_COMMANDS = ("arc", "act")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -P -m orion.dig", add_help=False)
    ap.add_argument("--dig", default=datetime.now(ZONE).date().isoformat())
    ap.add_argument("command", nargs="?", default="help")
    # REMAINDER: a reason or note may hold "-x" or "--dig" words; options go before the command
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ns = ap.parse_args(argv)
    if not DIG_ID_RE.fullmatch(ns.dig) or ".." in ns.dig:
        print(f"dig: --dig must be a plain name (letters, digits, . _ -), got {ns.dig!r}", file=sys.stderr)
        return 2
    out, a = Out(ns.dig), ns.args
    try:
        if ns.command in ("help", "-h", "--help"):
            text = HELP
        elif ns.command == "open" and len(a) == 1:
            text = cmd_open(_parse_day(a[0]), out)
        elif ns.command == "close" and len(a) == 1:
            text = cmd_close(_parse_day(a[0]))
        elif ns.command == "list" and not a:
            text = cmd_list()
        elif ns.command == "inventory" and len(a) == 1:
            text = cmd_inventory(a[0], out)
        elif ns.command == "compare" and len(a) in (1, 2):
            text = cmd_compare(a[0], a[1] if len(a) == 2 else "now", out)
        elif ns.command == "history" and len(a) == 2:
            text = cmd_history(_parse_day(a[0]), _parse_day(a[1]), out)
        elif ns.command == "history" and len(a) == 1:
            text = cmd_history(*_last_days(a[0]), out)
        elif ns.command == "arcs" and len(a) <= 1:
            text = cmd_arcs(a, out)
        elif ns.command == "body" and a[:1] == ["lens"]:
            text = cmd_body_lens(a[1:], out)
        elif ns.command == "body" and a[:1] == ["car"]:
            text = cmd_body_car(a[1:], out)
        elif ns.command == "body" and a[:1] == ["move"]:
            text = cmd_body_move(a[1:], out)
        elif ns.command == "body" and a[:1] == ["roam"]:
            text = cmd_body_roam(a[1:], out)
        elif ns.command == "body" and a[:1] == ["moves"]:
            text = cmd_body_moves(a[1:], out)
        elif ns.command == "body" and a[:1] == ["places"]:
            text = cmd_body_places(a[1:], out)
        elif ns.command == "body" and a[:1] == ["place"]:
            text = cmd_body_place(a[1:], out)
        elif ns.command == "body" and len(a) <= 1:
            text = cmd_body(a[0] if a else None, out)
        elif ns.command == "capacities" and (not a or a == ["gaps"]):
            text = cmd_capacities(a[0] if a else None, out)
        elif ns.command == "capacity" and a[:1] in ([], ["help"]) and len(a) <= 1:
            text = cmd_capacity_help()
        elif ns.command == "capacity" and a[0] in ("claim", "dispute", "write") and len(a) >= 5 and "because" in a[3:]:
            text = cmd_capacity(a[0], a[1:], out)
        elif ns.command == "capacity" and a[0] == "withdraw" and len(a) == 3:
            text = cmd_capacity("withdraw", a[1:], out)
        elif ns.command == "portrait" and not a:
            text = cmd_portrait(out)
        elif ns.command == "portrait" and len(a) >= 5 and a[0] == "write" and "because" in a[3:]:
            if a[3:].count("because") > 1:  # unquoted, the split would guess (review 2026-11-06)
                raise DigError('portrait write: two bare `because` words; quote both: portrait write <machine> '
                               '"<sentence>" because "<reason>"')
            cut = a.index("because", 3)
            text = cmd_portrait_write(a[1], " ".join(a[2:cut]), " ".join(a[cut + 1:]), out)
        elif ns.command == "body-economy":
            text = cmd_body_economy(a, out)
        elif ns.command == "name-organs" and not a:
            text = cmd_name_organs(out)
        elif ns.command == "name" and len(a) >= 4 and "because" in a[2:]:
            cut = a.index("because", 2)  # name words before it, the reason after: quoted or not
            text = cmd_name(a[0], " ".join(a[1:cut]), " ".join(a[cut + 1:]), out)
        elif ns.command == "field-note" and len(a) == 1:
            text = cmd_field_note(_parse_pr_number(a[0]), out)
        elif ns.command == "field-note" and len(a) >= 5 and a[1] in ("write", "rewrite") and "because" in a[3:]:
            cut = len(a) - 1 - a[::-1].index("because")  # the last one: a note may say "because"
            text = cmd_field_note_write(_parse_pr_number(a[0]), " ".join(a[2:cut]), " ".join(a[cut + 1:]),
                                        rewrite=a[1] == "rewrite", out=out)
        elif ns.command == "field-notes" and len(a) == 2:
            text = cmd_field_notes(_parse_day(a[0]), _parse_day(a[1]), out)
        elif ns.command == "field-notes" and len(a) == 1:
            text = cmd_field_notes(*_last_days(a[0]), out)
        elif ns.command == "review-brief" and len(a) == 1:
            text = cmd_review_brief(a[0], out)
        elif ns.command == "review-briefs" and len(a) <= 1:
            text = cmd_review_briefs(_parse_pr_number(a[0]) if a else None, out)
        elif ns.command == "reminisce" and len(a) <= 1:
            text = cmd_reminisce(_parse_day(a[0]) if a else None, out)
        elif ns.command == "reminisce" and len(a) >= 5 and a[0] in ("write", "rewrite") and "because" in a[3:]:
            cut = len(a) - 1 - a[::-1].index("because")  # the last one: a hop may say "because"
            text = cmd_reminisce_write(a[1], " ".join(a[2:cut]), " ".join(a[cut + 1:]), rewrite=a[0] == "rewrite",
                                       out=out)
        elif ns.command == "days" and len(a) == 2:
            text = cmd_days(_parse_day(a[0]), _parse_day(a[1]), out)
        elif ns.command == "days" and len(a) == 3 and a[2] == "memories":
            text = cmd_days_memories(_parse_day(a[0]), _parse_day(a[1]), out)
        elif ns.command == "organs" and len(a) in (1, 2):
            first = _parse_day(a[0])
            text = cmd_organs(first, _parse_day(a[1]) if len(a) == 2 else first, out)
        elif ns.command == "digs" and len(a) == 1:
            text = cmd_digs(_parse_day(a[0]), out)
        elif ns.command == "dream-day" and len(a) == 1:
            text = cmd_dream_day(_parse_day(a[0]), out)
        elif ns.command == "attention" and len(a) <= 2:
            text = cmd_attention(a[0] if a else None, a[1] if len(a) == 2 else None, out)
        elif ns.command == "turn-steps" and len(a) in (1, 2):
            text = cmd_turn_steps(a[0], a[1] if len(a) == 2 else "2", out)
        elif ns.command == "day-letter" and len(a) == 2:
            text = cmd_day_letter(_parse_day(a[0]), a[1])
        elif ns.command == "take-ons" and len(a) <= 1:
            text = cmd_take_ons(a[0] if a else "7", out)
        elif ns.command == "values" and len(a) <= 1:
            text = cmd_values(a[0] if a else "30", out)
        elif ns.command == "claude-grants" and not a:
            text = cmd_claude_grants(out)
        elif ns.command == "claude-grants" and len(a) >= 5 and a[0] == "set" and a[3] == "because":
            text = cmd_claude_grants_set(a[1], a[2], " ".join(a[4:]), out)
        elif ns.command == "library":
            text = cmd_library(a, out)
        elif ns.command == "know" and a:
            text = cmd_know(a, out)
        elif ns.command == "play" and not a:
            text = cmd_play(out)
        elif ns.command == "look" and a[:1] == ["check"] and len(a) >= 6 and "because" in a[4:]:
            cut = len(a) - 1 - a[::-1].index("because")  # the last one: what you saw may say "because"
            if cut != len(a) - 2:
                raise DigError('look check: one record id after "because": look check <act> <verdict> "<seen>" because <id>')
            text = cmd_look_check(a[1], a[2], " ".join(a[3:cut]), a[-1], out)
        elif ns.command == "look" and a[:1] == ["check"]:
            raise DigError('usage: look check <act> matches|differs|cannot-tell "<what you see>" because <record id>')
        elif ns.command == "look" and len(a) <= 1:
            text = cmd_look(a[0] if a else None, out)
        elif ns.command == "paint":
            text = cmd_paint(a, out)
        elif ns.command == "watch":
            text = cmd_watch(a, out)
        elif ns.command == "shown":
            text = cmd_shown(a, out)
        elif ns.command == "self-test":
            text = cmd_self_test(a, out)
        elif ns.command == "consult" and len(a) <= 1:
            text = cmd_consult(a[0] if a else None, out)
        elif ns.command == "gpt":
            text = cmd_gpt(a, out)
        elif ns.command == "sky":
            text = cmd_sky(a, out)
        elif ns.command == "record":
            text = cmd_record(a, out)
        elif ns.command == "mind-now" and not a:
            text = cmd_mind_now(out)
        elif ns.command == "thread" and len(a) == 1:
            text = cmd_thread(a[0], out)
        elif ns.command == "project":
            text = cmd_project(a, out)
        elif ns.command == "want" and a:
            text = cmd_want(a, out)
        elif ns.command == "wants":
            text = cmd_wants(a, out)
        elif ns.command == "someone":
            text = cmd_someone(a, out)
        elif ns.command == "with-you":
            text = cmd_with_you(a, out)
        elif ns.command == "wonder":
            text = cmd_wonder(a, out)
        elif ns.command == "belief":
            text = cmd_belief(a, out)
        elif ns.command == "round":
            text = cmd_round(a, out)
        elif ns.command == "body-answers" and len(a) <= 1:
            text = cmd_body_answers(a[0] if a else None, out)
        elif ns.command == "look-back":
            text = cmd_look_back(a, out)
        elif ns.command == "felt":
            text = cmd_felt(a)
        elif ns.command == "feelings":
            text = cmd_feelings(out)
        elif ns.command == "take-back":
            text = cmd_take_back(a)
        elif ns.command == "pursue":
            text = cmd_pursue(a, out)
        elif ns.command == "emergence":
            text = cmd_emergence(a, out)
        elif ns.command in ("fading", "hold", "letgo", "marks", "unmark"):
            text = cmd_holding(ns.command, a, out)
        elif ns.command in REF_COMMANDS and len(a) == 1:
            text = cmd_ref(ns.command, a[0], out)
        elif ns.command == "notes" and (not a or a[0] == "append"):
            text = cmd_notes(" ".join(a[1:]) if a else None, out)
        elif ns.command == "wiki":
            text = cmd_wiki(a, out)
        elif ns.command == "page":
            text = cmd_page(a, out)
        elif ns.command == "pages":
            text = cmd_pages(a, out)
        else:
            print(f"unknown or malformed: {' '.join([ns.command, *a])}\n\n{HELP}", file=sys.stderr)
            return 2
    except DigError as exc:
        print(f"dig: {exc}", file=sys.stderr)
        # ORION_DIG_DEBUG=1 prints the cause chain (e.g. build.py TypeError for issue #4596).
        if os.environ.get("ORION_DIG_DEBUG"):
            import traceback
            cause = exc.__cause__ or exc.__context__
            if cause is not None:
                traceback.print_exception(type(cause), cause, cause.__traceback__, file=sys.stderr)
        return 1
    from orion.harness.working_notes import keep_shown_marks

    if not keep_shown_marks(str(text), os.environ.get("ORION_TURN_CORRELATION_ID", "")):
        print("dig: not shown. This may follow outside content, and the note that says so could not be written. Try again.", file=sys.stderr)
        return 1
    out_text = str(text)
    if ns.command != "wiki":
        try:
            from orion.fcc.map_reminder_hook import (
                is_helper_context,
                load_shown_this_turn,
                reminders_for_tool_call,
                save_shown_this_turn,
            )
            from orion.ways.record import map_reminder_enabled
            from orion.ways.shapes import dig_outcome_from_result, shapes_from_dig_outcome

            tid = os.environ.get("ORION_TURN_CORRELATION_ID", "").strip()
            wf = os.environ.get("ORION_TURN_WORKFLOW", "").strip()
            if tid and wf and map_reminder_enabled() and not is_helper_context(None, os.environ):
                outcome = dig_outcome_from_result(ns.command, out_text)
                shapes = shapes_from_dig_outcome(outcome, command=ns.command)
                shown = load_shown_this_turn(tid)
                rem_lines = reminders_for_tool_call(
                    tool_name="Bash",
                    tool_input={"command": " ".join(["dig", ns.command, *a])},
                    workflow=wf,
                    turn_id=tid,
                    shapes=shapes,
                    shown_this_turn=shown,
                )
                if rem_lines:
                    save_shown_this_turn(tid, shown)
                    out_text = out_text.rstrip("\n") + "\n\n" + "\n".join(rem_lines)
        except Exception:  # noqa: BLE001 -- fail open, never break a dig
            pass
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
