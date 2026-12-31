#!/usr/bin/env python3
"""Nightly checked copy of the live AI Town (circe) onto athena.

The town runs on circe, so the database job beside this file cannot reach it. This
job asks circe for a Convex export (the town keeps running), copies it here, and
keeps it only when these checks pass:

1. every file's SHA-256 here equals the one taken on circe;
2. the export loads into a throwaway server of the same version as the live one and
   exports again with every table identical, and the saved world is in it;
3. rows the town writes together are all there, and most of its history still is.

Then it writes the copy's time to circe. services/orion-ai-town/scripts/pre_rebuild.sh
reads that file and refuses a town deploy when it is missing or over 24 hours old.
Staging, retention, lock, status files and the failure card come from the database job.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import shlex
import shutil
import socket
import subprocess
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from scripts.backup.orion_backup_databases import TOWN_BACKUP_DISK, Target, run_backup
from scripts.backup.orion_backup_mnt_scripts import (
    DEFAULT_NOTIFY_URL,
    _utc_iso,
    parse_snapshot_age_utc,
    send_crash_notification,
)

TOWN_HOST = "circe@circe"
TOWN_CONTAINER = "orion-ai-town-backend-1"
TOWN_UPSTREAM = "/mnt/scripts/Orion-Sapienform/services/orion-ai-town/upstream"
TOWN_DATA = "/mnt/telemetry/orion-circe/ai-town"
# pre_rebuild.sh reads this file; tests/test_orion_backup_ai_town.py holds the two together.
MARKER = f"{TOWN_DATA}/backup-checked.txt"
NODE_IMAGE = "node:20-alpine"
LABEL = "orion.aitown-restore-test"
COPIED_FILES = ("export.zip", "server-settings.env")
# An emptied town exports cleanly (circe served an empty world for 33 h on 2026-08-31).
# Same floor as resume_compact_convex_data.sh.
MIN_DOCUMENTS = 1000
LOSS_BASELINE = "count-loss-from"
# The town deletes old rows from these on purpose (vacuumOldEntries in upstream's crons.ts).
TRIMMED_TABLES = ("inputs", "memories", "memoryEmbeddings")
# Rows outside those tables in the copy made by hand on 2026-12-24 (221,776 documents in all):
# the reference until a first copy is kept here.
FIRST_HISTORY = 71_667


def _run(cmd: list[str], *, log: list[str], timeout: int, stdin: str | None = None,
         env: dict[str, str] | None = None) -> str:
    log.append("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, **env} if env else None)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])}... exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-600:]}")
    return proc.stdout


def _ssh(script: str, *, log: list[str], timeout: int = 60) -> str:
    return _run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", TOWN_HOST, "bash -s"],
                log=log, timeout=timeout, stdin="set -euo pipefail\numask 077\n" + script)


def export_from_circe(dest: Path, *, run_name: str, log: list[str]) -> dict[str, str]:
    """Export on circe, copy the files here, remove circe's copy. Returns what the
    restore check needs: circe's checksums, the server's image id, the CLI version."""
    remote = shlex.quote(f"{TOWN_DATA}/exports/{run_name}")
    cli = (f'docker run --rm --init --network host -u "$(id -u):$(id -g)" -e HOME=/tmp '
           f"-v {TOWN_UPSTREAM}:/app -v {remote}:/out -w /app {NODE_IMAGE} npx convex")
    try:
        # stdin is this script, so no command in it may read stdin.
        out = _ssh(
            # A run that lost circe midway leaves private files there: clear them first. The
            # pattern is this job's run ids only, and its lock means no other run is using one.
            f"for old in {TOWN_DATA}/exports/????-??-??T??-??-??Z-*/; do\n"
            f"  if [ -d \"$old\" ]; then (cd \"$old\" && rm -f -- {' '.join(COPIED_FILES)}) && rmdir -- \"$old\" || true; fi\n"
            f"done\n"
            f"mkdir -p {remote}\n"
            f"timeout 1500 {cli} export --include-file-storage --path /out/export.zip </dev/null >&2\n"
            f"timeout 120 {cli} env list </dev/null > {remote}/server-settings.env\n"
            f"cd {remote}\n"
            f"sha256sum {' '.join(COPIED_FILES)}\n"
            f"echo \"image $(docker inspect {TOWN_CONTAINER} --format '{{{{.Image}}}}')\"\n"
            f"echo \"cli $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"version\"])' "
            f"{TOWN_UPSTREAM}/node_modules/convex/package.json)\"\n",
            log=log, timeout=1800,
        )
        _run(["scp", "-q", "-o", "BatchMode=yes", *(f"{TOWN_HOST}:{TOWN_DATA}/exports/{run_name}/{f}" for f in COPIED_FILES),
              str(dest)], log=log, timeout=600)
    finally:
        try:
            _ssh(f"cd {remote} && rm -f -- {' '.join(COPIED_FILES)} && cd .. && rmdir -- {remote}\n", log=log)
        except Exception as exc:  # noqa: BLE001 - must not mask the capture error
            log.append(f"WARNING: could not remove circe's temporary export {run_name}: {exc}")
    facts: dict[str, str] = {}
    for line in out.splitlines():
        first, _, second = line.partition(" ")
        if first in ("image", "cli"):
            facts[first] = second.strip()
        else:
            facts[second.strip()] = first
    missing = [k for k in (*COPIED_FILES, "image", "cli") if not facts.get(k)]
    if missing:
        raise RuntimeError(f"circe did not report: {', '.join(missing)}")
    return facts


def check_checksums(dest: Path, facts: dict[str, str]) -> None:
    for name in COPIED_FILES:
        with (dest / name).open("rb") as handle:
            here = hashlib.file_digest(handle, "sha256").hexdigest()
        if here != facts[name]:
            raise RuntimeError(f"checksum of {name} here ({here}) is not the one from circe ({facts[name]})")


def read_export(path: Path) -> tuple[dict[str, Counter], dict[str, list[dict]]]:
    """Every table as a count of document hashes, plus the world documents.
    Stored files are compared by name and content; _tables is rebuilt on import. Any other
    system folder is refused: this check would not be comparing it."""
    tables: dict[str, Counter] = {}
    worlds: dict[str, list[dict]] = {"worlds": [], "simState": []}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            table, _, rest = name.partition("/")
            if table == "_storage" and rest and not rest.endswith(".jsonl"):
                tables.setdefault("_storage", Counter())[f"{rest} {hashlib.sha256(archive.read(name)).hexdigest()}"] += 1
            if table.startswith("_") and table not in ("_storage", "_tables"):
                raise RuntimeError(f"the export has a part this check cannot compare: {name}")
            if rest != "documents.jsonl" or table.startswith("_"):
                continue
            counts = tables.setdefault(table, Counter())
            with archive.open(name) as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    doc = json.loads(line)
                    counts[hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()] += 1
                    if table in worlds:
                        worlds[table].append(doc)
    return tables, worlds


def compare_exports(original: Path, restored: Path) -> dict[str, int]:
    """Row count per table. Raises unless the restored copy is identical and holds a world."""
    before, worlds = read_export(original)
    after, restored_worlds = read_export(restored)
    different = [
        f"{t} ({before.get(t, Counter()).total()} exported, {after.get(t, Counter()).total()} restored)"
        for t in sorted(set(before) | set(after)) if before.get(t, Counter()) != after.get(t, Counter())
    ]
    if different:
        raise RuntimeError(f"the restored town differs from the export in: {', '.join(different)}")
    if not any(w.get("players") for w in restored_worlds["worlds"]) or not restored_worlds["simState"]:
        raise RuntimeError("the export has no saved world with residents in it")
    counts = {t: c.total() for t, c in sorted(before.items())}
    if sum(counts.values()) < MIN_DOCUMENTS:
        raise RuntimeError(f"the export holds only {sum(counts.values())} documents: the town looks emptied")
    return counts


def check_same_moment(export: Path, *, log: list[str]) -> str:
    """Returns the world's status in the export: running, or how it was paused. Rows the town writes in one step must all be in the export, or it mixes two moments.
    Each input takes the next number from a counter (nextInputNumber in the town's
    abstractGame.ts), and each memory is saved with its embedding. The restore check cannot
    see this: it compares the export with itself."""
    rows: dict[str, list[dict]] = {}
    with zipfile.ZipFile(export) as archive:
        names = set(archive.namelist())
        for table in ("inputs", "inputCounters", "engines", "memories", "memoryEmbeddings", "worldStatus"):
            name = f"{table}/documents.jsonl"
            rows[table] = [json.loads(line) for line in archive.open(name) if line.strip()] if name in names else []
    numbers: dict[str, set[float]] = {row["engineId"]: set() for row in rows["inputCounters"]}
    for row in rows["inputs"]:
        numbers.setdefault(row["engineId"], set()).add(row["number"])
    following = {row["engineId"]: row["nextNumber"] for row in rows["inputCounters"]}
    done = {row["_id"]: row.get("processedInputNumber", -1) for row in rows["engines"]}
    for engine, used in numbers.items():
        if not used:  # a town idle for 14 days has trimmed them all
            log.append(f"WARNING: no inputs in the export, though the counter says {following[engine]:.0f} comes next")
            continue
        upcoming = following.get(engine)
        if done.get(engine, -1) > max(used):  # even when the counter is as old as the inputs
            raise RuntimeError(
                f"the export mixes two moments: its last input is number {max(used):.0f}, "
                f"but the town's engine had already processed number {done[engine]:.0f}"
            )
        if upcoming is not None and upcoming > max(used) + 1 and max(used) == done.get(engine):
            # recoverFrozenEngine deletes every input after the last processed one and leaves the counter alone.
            log.append(f"WARNING: the last {upcoming - max(used) - 1:.0f} input numbers are missing and none are waiting: "
                       "normal after recoverFrozenEngine, otherwise the export may have missed new inputs")
        elif upcoming != max(used) + 1:
            raise RuntimeError(
                f"the export mixes two moments: its last input is number {max(used):.0f}, "
                f"but the town's counter says {upcoming} comes next"
            )
        if len(used) != max(used) - min(used) + 1:  # new inputs go on the end, so a gap is a deletion, not a mix
            log.append(f"WARNING: {max(used) - min(used) + 1 - len(used):.0f} input numbers are missing in the middle")
    embeddings = {row["_id"] for row in rows["memoryEmbeddings"]}
    lost = sum(row["embeddingId"] not in embeddings for row in rows["memories"])
    if lost:  # only a warning: the town trims the two tables in separate steps
        log.append(f"WARNING: {lost} memories have no embedding in the export")
    return ", ".join(row["status"] for row in rows["worldStatus"])


def check_against_kept_copies(counts: dict[str, int], snapshots: Path, *, log: list[str]) -> None:
    """The restore check compares an export with itself, so it cannot see rows the export
    left out. The kept copies are the outside reference. Refuse a town with under half the
    history of the fullest one (not the newest: a slow loss would drag that down with it),
    and warn about any single table that halved since the newest. After a loss Juniper meant,
    the file LOSS_BASELINE beside the copies holds when she accepted it and the rows left then:
    only later copies count, and until there is one, that number does."""
    kept = {p.parent.name: json.loads(p.read_text())["tables"] for p in sorted(snapshots.glob("[0-9]*/checked.json"))}
    accept = snapshots.parent / LOSS_BASELINE
    fullest, most = "the hand-made copy of 2026-12-24", FIRST_HISTORY
    if accept.exists():
        when, _, rows = accept.read_text().strip().partition(" ")
        since = parse_snapshot_age_utc(when)
        if since is None or since > dt.datetime.now(dt.timezone.utc) or not rows.isdigit():
            raise RuntimeError(f"{accept} must hold a past time and a row count, like '2026-12-25T10-00-00Z 71667'")
        fullest, most = f"the loss accepted at {when}", int(rows)
        log.append(f"loss is measured from {most} rows and only from copies taken since {when} ({accept})")
        kept = {name: tables for name, tables in kept.items() if parse_snapshot_age_utc(name) >= since}

    def history(tables: dict[str, int]) -> int:
        return sum(n for t, n in tables.items() if t not in TRIMMED_TABLES)

    if kept:
        for table, was in sorted(kept[max(kept)].items()):
            if counts.get(table, 0) * 2 < was:
                log.append(f"WARNING: {table} has {counts.get(table, 0)} rows; the last copy had {was}")
        fullest = max(kept, key=lambda name: history(kept[name]))
        most = history(kept[fullest])
    if history(counts) * 2 < most:
        raise RuntimeError(
            f"the town's history fell from {most} rows in {fullest} to {history(counts)}; "
            f"if Juniper meant that loss: date -u '+%Y-%m-%dT%H-%M-%SZ {history(counts)}' > {accept}"
        )


def ensure_server_image(images_dir: Path, image_id: str, *, log: list[str]) -> str:
    """The live server's exact version, kept as a file: the registry has dropped it.
    Returns a local tag. Image ids differ between the two hosts' Docker stores, so the
    file and the tag are named by circe's id."""
    short = image_id.removeprefix("sha256:")
    if len(short) != 64 or not short.isalnum():
        raise RuntimeError(f"unexpected image id from circe: {image_id!r}")
    tag = f"aitown-restore-test:{short[:12]}"
    saved = images_dir / f"{short}.tar.zst"
    if not saved.exists():
        images_dir.mkdir(parents=True, exist_ok=True)
        part = images_dir / f".{short}.part"
        part.unlink(missing_ok=True)
        _run(["bash", "-o", "pipefail", "-c",
              f"ssh -o BatchMode=yes {TOWN_HOST} docker image save {image_id} | zstd -q -3 -T4 -o {shlex.quote(str(part))}"],
             log=log, timeout=1200)
        part.replace(saved)
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True, timeout=60).returncode != 0:
        out = _run(["bash", "-o", "pipefail", "-c", f"zstd -dc {shlex.quote(str(saved))} | docker load"], log=log, timeout=600)
        # Saved by id, so it loads untagged and cannot move a tag athena uses.
        loaded = [line.rsplit(" ", 1)[1] for line in out.splitlines() if line.startswith("Loaded image ID: ")]
        if len(loaded) != 1:
            raise RuntimeError(f"docker load did not name one image id: {out.strip()[-300:]}")
        _run(["docker", "tag", loaded[0], tag], log=log, timeout=60)
    return tag


def _remove_test_containers(log: list[str]) -> None:
    """Everything a restore test started, this run's or a killed one's. The job's lock
    means no other run is using them. Never raises: it must not hide the real result."""
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"label={LABEL}"],
                             capture_output=True, text=True, timeout=60).stdout.split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=120)
    except Exception as exc:  # noqa: BLE001
        log.append(f"WARNING: could not remove the restore test's containers: {exc}")


def _install_cli(cli_dir: Path, version: str, *, user: str, log: list[str]) -> None:
    """Install beside, then rename, so a half-finished install is never reused."""
    if cli_dir.exists():
        return
    part = cli_dir.with_name(f".{cli_dir.name}.part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    (part / "package.json").write_text('{"name":"restore-test","private":true}\n')
    _run(["docker", "run", "--rm", "--init", "--label", LABEL, "-u", user, "-e", "HOME=/tmp", "-v", f"{part}:/app", "-w", "/app",
          NODE_IMAGE, "npm", "install", "--no-audit", "--no-fund", f"convex@{version}"], log=log, timeout=600)
    part.replace(cli_dir)


def _answers(name: str) -> bool:
    try:
        return subprocess.run(["docker", "exec", name, "curl", "-fsS", "-m", "3", "http://127.0.0.1:3210/version"],
                              capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def restore_check(export: Path, *, tag: str, cli_version: str, cli_dir: Path, scratch: Path, log: list[str]) -> dict[str, int]:
    """Load the export into a throwaway server, export it again, compare."""
    name = f"aitown-restore-test-{os.getpid()}"
    user = f"{os.getuid()}:{os.getgid()}"
    _remove_test_containers(log)
    try:
        _install_cli(cli_dir, cli_version, user=user, log=log)
        scratch.mkdir()
        # No mounts and no host port: --rm takes the whole server and its data away.
        _run(["docker", "run", "-d", "--rm", "--init", "--name", name, "--label", LABEL, "--memory", "12g", "--cpus", "4",
              "-e", "INSTANCE_NAME=aitown-restore-test", "-e", "INSTANCE_SECRET",
              "-e", "CONVEX_CLOUD_ORIGIN=http://127.0.0.1:3210", "-e", "CONVEX_SITE_ORIGIN=http://127.0.0.1:3211",
              "-e", "DISABLE_BEACON=true", tag], log=log, timeout=120, env={"INSTANCE_SECRET": secrets.token_hex(32)})
        deadline = time.monotonic() + 180
        while not _answers(name):
            if time.monotonic() > deadline:
                raise RuntimeError("the throwaway town server did not start within 180 s")
            time.sleep(2)
        key = _run(["docker", "exec", name, "./generate_admin_key.sh"], log=log, timeout=60).strip().splitlines()[-1].strip()

        def convex(*args: str) -> None:
            _run(["docker", "run", "--rm", "--init", "--label", LABEL, "--network", f"container:{name}", "-u", user, "-e", "HOME=/tmp",
                  "-e", "CONVEX_SELF_HOSTED_URL=http://127.0.0.1:3210", "-e", "CONVEX_SELF_HOSTED_ADMIN_KEY",
                  "-v", f"{cli_dir}:/app", "-v", f"{export}:/in/export.zip:ro", "-v", f"{scratch}:/out", "-w", "/app",
                  NODE_IMAGE, "npx", "convex", *args], log=log, timeout=1500, env={"CONVEX_SELF_HOSTED_ADMIN_KEY": key})

        convex("import", "--replace-all", "-y", "/in/export.zip")
        convex("export", "--include-file-storage", "--path", "/out/roundtrip.zip")
        return compare_exports(export, scratch / "roundtrip.zip")
    finally:
        _remove_test_containers(log)
        shutil.rmtree(scratch, ignore_errors=True)


def capture_town(dest: Path, *, log: list[str]) -> None:
    root = dest.parent.parent
    dest.mkdir(parents=True)
    facts = export_from_circe(dest, run_name=dest.name.removeprefix(".incomplete-"), log=log)
    check_checksums(dest, facts)
    world = check_same_moment(dest / "export.zip", log=log)
    tag = ensure_server_image(root / "server-images", facts["image"], log=log)
    counts = restore_check(dest / "export.zip", tag=tag, cli_version=facts["cli"],
                           cli_dir=root / "cli" / facts["cli"], scratch=dest / "restore-scratch", log=log)
    check_against_kept_copies(counts, dest.parent, log=log)
    (dest / "checked.json").write_text(json.dumps(
        {"sha256": {n: facts[n] for n in COPIED_FILES}, "server_image": facts["image"], "convex_cli": facts["cli"],
         "world_status": world, "documents": sum(counts.values()), "tables": counts}, indent=2) + "\n")


def write_marker(run_id: str, snapshot_path: str) -> None:
    """Tell circe when the newest checked copy was taken (the run's start, so the age is never understated)."""
    taken = parse_snapshot_age_utc(run_id)
    if taken is None:
        raise RuntimeError(f"cannot read a time from run id {run_id}")
    line = shlex.quote(f"{_utc_iso(taken)} {snapshot_path}")
    _ssh(f"printf '%s\\n' {line} > {MARKER}.tmp\nmv -- {MARKER}.tmp {MARKER}\n", log=[])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checked nightly copy of the live AI Town.")
    parser.add_argument("--disk", type=Path, default=TOWN_BACKUP_DISK)
    parser.add_argument("--notify-url", default=os.environ.get("ORION_BACKUP_NOTIFY_URL", DEFAULT_NOTIFY_URL))
    parser.add_argument("--notify-token", default=os.environ.get("ORION_BACKUP_NOTIFY_TOKEN"))
    args = parser.parse_args(argv)
    os.umask(0o077)  # the export and the server settings are private
    try:
        outcome = run_backup(
            storage_warm=args.disk,
            targets=[Target("ai-town", lambda dest, log: capture_town(dest, log=log))],
            notify_url=args.notify_url, notify_token=args.notify_token,
        )
        if outcome.status == "success":
            write_marker(outcome.run_id, outcome.targets[0]["snapshot_path"])
    except Exception as exc:  # noqa: BLE001 - alert, then fail
        send_crash_notification("AI Town", exc, node_name=socket.gethostname(),
                                notify_url=args.notify_url, notify_token=args.notify_token)
        raise
    print(json.dumps(asdict(outcome), sort_keys=True))
    return 0 if outcome.status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
