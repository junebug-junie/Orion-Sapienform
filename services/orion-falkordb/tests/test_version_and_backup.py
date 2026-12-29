"""FalkorDB's version is pinned, and no upgrade starts without a copy of the graph data."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from orion.body_atlas.sources import is_scratch_graph
from orion.schemas.notify import NotificationRequest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "pre_rebuild.sh"

FAKE_DOCKER = """#!/usr/bin/env bash
echo "$*" >> "$FAKE_LOG"
case "$*" in
  inspect*StartedAt*) echo "${FAKE_STARTED:-t2}" ;;
  inspect*)
    case "$FAKE_STATE" in
      running) echo "true $FAKE_DATA" ;;
      stopped) echo "false $FAKE_DATA" ;;
      absent) echo "Error: No such object: fake" >&2; exit 1 ;;
      *) echo "permission denied" >&2; exit 1 ;;
    esac ;;
  *"MODULE LIST") printf 'name\\nvectorset\\nver\\n1\\nname\\ngraph\\nver\\n41811\\npath\\n' ;;
  *"ACL LIST") [ "$FAKE_LOGINS" = down ] && { echo "Error: no answer"; exit 0; }; printf 'user default on nopass ~* &* +@all\r\nuser orion_explorer on #ab ~g -@all +graph.ro_query\r\n' ;;
  *"ACL USERS") printf '%s\n' $FAKE_LOGINS_AFTER ;;
  "exec -i "*users.acl*) [ "$FAKE_LOGINS" != readonly ] || exit 1; cat > "$FAKE_DATA/users.acl" ;;
  *" TIME") printf '100\\n5\\n' ;;
  *" BGSAVE")
    if [ "$(grep -c BGSAVE "$FAKE_LOG")" -le "$FAKE_BUSY" ]; then
      echo "ERR Background save already in progress"
    else
      echo "Background saving started"
    fi ;;
  *GRAPH.LIST)
    n=$(grep -c GRAPH.LIST "$FAKE_LOG")
    if [ "$FAKE_LIST" = empty ]; then exit 0; fi
    if [ "$FAKE_LIST" = crash ] && [ "$n" -gt 1 ]; then echo "LOADING Redis is loading the dataset in memory"; exit 1; fi
    printf 'a\\nb\\n' ;;
  *" PING") [ "$FAKE_LIST" = down ] || echo PONG ;;
  *GRAPH.RO_QUERY*) [ "$FAKE_LIST" != crash ] || { echo "LOADING Redis is loading the dataset in memory"; exit 0; }; printf 'count\\n%s\\nstats\\n' "${FAKE_COUNT:-7}" ;;
  *"INFO persistence") printf 'rdb_bgsave_in_progress:%s\\r\\nrdb_last_save_time:%s\\r\\nrdb_last_bgsave_status:%s\\r\\n' "$FAKE_SAVING" "$FAKE_SAVED" "$FAKE_STATUS" ;;
esac
"""


def _run(tmp_path: Path, *, logins="", state="running", busy=0, saving=0, saved=100, status="ok", data=b"REDIS0013graphs", wait=1):
    (tmp_path / "bin").mkdir(exist_ok=True)
    fake = tmp_path / "bin" / "docker"
    fake.write_text(FAKE_DOCKER)
    fake.chmod(0o755)
    (tmp_path / "data").mkdir(exist_ok=True)
    if data is not None:
        (tmp_path / "data" / "dump.rdb").write_bytes(data)
    proc = subprocess.run(
        ["bash", str(SCRIPT)], capture_output=True, text=True, timeout=30,
        env={
            **os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "FALKORDB_CONTAINER": "fake", "FALKORDB_DATA_DIR": str(tmp_path / "data"),
            "FALKORDB_BACKUP_DIR": str(tmp_path / "backups"), "FALKORDB_SAVE_WAIT_SEC": str(wait),
            "FAKE_LOG": str(tmp_path / "calls"), "FAKE_DATA": str(tmp_path / "data"), "FAKE_STATE": state,
            "FAKE_LIST": "", "FAKE_BUSY": str(busy), "FAKE_SAVING": str(saving), "FAKE_SAVED": str(saved), "FAKE_STATUS": status, "FAKE_LOGINS": logins,
        },
    )
    return proc, sorted((tmp_path / "backups").glob("*.rdb"))


def test_the_image_is_an_exact_version_and_env_cannot_change_it():
    image = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["falkordb"]["image"]
    assert re.fullmatch(r"falkordb/falkordb:v\d+\.\d+\.\d+", image), image
    assert "FALKORDB_IMAGE" not in (ROOT / ".env_example").read_text()


def test_the_pull_can_run_the_backup():
    assert os.access(SCRIPT, os.X_OK), "the rebuild script skips a pre_rebuild.sh that is not executable"


def test_a_fresh_save_is_copied_under_the_running_version(tmp_path):
    proc, copies = _run(tmp_path, wait=5)
    assert proc.returncode == 0, proc.stderr
    assert [c.name.split("-")[1] for c in copies] == ["41811"]
    assert copies[0].read_bytes() == b"REDIS0013graphs"
    assert copies[0].stat().st_mode & 0o077 == 0
    assert "BGSAVE" in (tmp_path / "calls").read_text()
    assert copies[0].with_suffix(".counts").read_text() == "a\t7\t7\nb\t7\t7\n"


def test_a_save_already_running_is_not_taken_for_ours(tmp_path):
    proc, _ = _run(tmp_path, busy=1, wait=5)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "calls").read_text().count("BGSAVE") == 2


@pytest.mark.parametrize("bad", [{"busy": 99}, {"saving": 1}, {"saved": 99}, {"status": "err"}, {"data": None}])
def test_no_good_save_stops_the_rebuild(tmp_path, bad):
    proc, copies = _run(tmp_path, **{"wait": 3, **bad})
    assert proc.returncode != 0 and copies == []
    assert "left as it is" in proc.stderr


def test_a_docker_error_is_not_taken_for_an_absent_database(tmp_path):
    proc, copies = _run(tmp_path, state="error")
    assert proc.returncode != 0 and copies == []


def test_a_first_install_has_nothing_to_copy(tmp_path):
    proc, copies = _run(tmp_path, state="absent", data=None)
    assert proc.returncode == 0 and copies == []


@pytest.mark.parametrize("state", ["stopped", "absent"])
def test_a_database_that_is_not_running_is_still_copied(tmp_path, state):
    proc, copies = _run(tmp_path, state=state)
    assert proc.returncode == 0 and len(copies) == 1
    assert copies[0].name.startswith("dump-stopped-rdb0013-")


def test_a_stopped_database_without_its_file_stops_the_rebuild(tmp_path):
    proc, _ = _run(tmp_path, state="stopped", data=None)
    assert proc.returncode != 0


def test_old_copies_of_another_version_are_kept(tmp_path):
    (tmp_path / "backups").mkdir()
    for name in ["dump-41000-20260101T000000Z.rdb", *(f"dump-41811-2026010{i}T000000Z.rdb" for i in range(1, 5))]:
        (tmp_path / "backups" / name).write_bytes(b"old")
    proc, copies = _run(tmp_path, wait=5)
    assert proc.returncode == 0, proc.stderr
    assert "dump-41000-20260101T000000Z.rdb" in [c.name for c in copies]
    same = [c for c in copies if c.name.startswith("dump-41811-")]
    assert len(same) == 3
    assert same[-1].read_bytes() == b"REDIS0013graphs", "the copy just made must survive"


def test_quotes_and_comments_in_env_are_read_like_compose_does(tmp_path):
    service = tmp_path / "service"
    (service / "scripts").mkdir(parents=True)
    script = service / "scripts" / "pre_rebuild.sh"
    script.write_text(SCRIPT.read_text())
    (service / ".env").write_text(f'NODE_NAME="node1"\nFALKORDB_DATA_DIR={tmp_path / "data"}  # disk\n')
    fake = tmp_path / "docker"
    fake.write_text('#!/usr/bin/env bash\necho "$*" >> "$FAKE_LOG"\necho "No such object" >&2\nexit 1\n')
    fake.chmod(0o755)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "dump.rdb").write_bytes(b"graphs")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FALKORDB_")}
    env |= {"PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_LOG": str(tmp_path / "calls"),
            "FALKORDB_BACKUP_DIR": str(tmp_path / "backups")}
    proc = subprocess.run(["bash", str(script)], capture_output=True, text=True, timeout=30, env=env)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "calls").read_text().strip().endswith("orion-node1-falkordb")
    assert len(list((tmp_path / "backups").glob("*.rdb"))) == 1


def _post(tmp_path: Path, *, marker="copy", before="a\t7\t7\nb\t7\t7\n", now="7", notify=0, graphs="", started="t2",
          token="", pin="4.18.11", root=ROOT, logins=None, after="default orion_explorer orion_curiosity", explorer=""):
    (tmp_path / "bin").mkdir(exist_ok=True)
    fakes = {"docker": FAKE_DOCKER, "curl": '#!/usr/bin/env bash\necho "$*" >> "$FAKE_LOG.curl"\nexit "$FAKE_NOTIFY"\n'}
    for name, body in fakes.items():
        (tmp_path / "bin" / name).write_text(body)
        (tmp_path / "bin" / name).chmod(0o755)
    backups = tmp_path / "backups"
    backups.mkdir(exist_ok=True)
    if marker == "copy":
        copy = backups / "dump-41811-x"
        if before is not None:
            copy.with_suffix(".counts").write_text(before)
        (backups / "this-restart").write_text(f"{copy}\t2026-12-25T00:00:00Z\tt1\n")
    elif marker == "none":
        (backups / "this-restart").write_text("none\tnone\tnone\n")
    (tmp_path / "notify.env").write_text(f"API_TOKEN={token}\n")
    (tmp_path / "explorer.env").write_text(explorer)
    if logins is not None:
        (backups / "this-restart.logins").write_text(logins)
    proc = subprocess.run(
        ["bash", str(root / "scripts" / "post_rebuild.sh")], capture_output=True, text=True, timeout=30,
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FALKORDB_CONTAINER": "fake",
             "FALKORDB_BACKUP_DIR": str(backups), "FAKE_LOG": str(tmp_path / "calls"), "FAKE_COUNT": now,
             "FAKE_NOTIFY": str(notify), "FAKE_LIST": graphs, "FAKE_STARTED": started, "FALKORDB_START_WAIT_SEC": "1",
             "FALKORDB_NOTIFY_ENV": str(tmp_path / "notify.env"), "FALKORDB_PIN": pin,
             "FAKE_LOGINS_AFTER": after, "FALKORDB_EXPLORER_ENV": str(tmp_path / "explorer.env")},
    )
    sent = tmp_path / "calls.curl"
    record = json.loads(sent.read_text().split(" -d ", 1)[1]) if sent.exists() else None
    return proc, record


@pytest.mark.parametrize("before,now,ok", [
    ("a\t7\t7\nb\t7\t7\n", "7", True),
    ("a\t9\t9\nb\t1\t1\n", "7", True),  # services keep writing
    ("a\t7\t7\nb\t7\t7\nc\t7\t7\n", "7", False),  # c is gone
    ("a\t7\t7\nb\t0\t0\n", "0", False),  # a came back empty
    ("a\t7\t7\nt_assertion_43\t1\t0\nx_livetest2\t1\t0\n", "7", True),  # tests dropped theirs
])
def test_a_lost_graph_fails_the_rebuild(tmp_path, before, now, ok):
    proc, record = _post(tmp_path, before=before, now=now)
    assert (proc.returncode == 0) is ok, proc.stdout + proc.stderr
    assert ("LOST" in proc.stdout) is not ok
    assert record["severity"] == ("info" if ok else "error")


def test_the_restart_is_recorded_with_its_version_and_data_time(tmp_path):
    _, record = _post(tmp_path)
    assert record["source_service"] == "orion-falkordb"
    assert record["context"] == {"version": "41811", "data_as_of": "2026-12-25T00:00:00Z", "copy": "dump-41811-x"}
    NotificationRequest.model_validate(record)


def test_running_another_version_than_the_pinned_one_fails(tmp_path):
    proc, record = _post(tmp_path, pin="")  # empty: the pin comes from docker-compose.yml
    tag = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["falkordb"]["image"].split(":v")[1]
    major, minor, patch = map(int, tag.split("."))
    want = major * 10000 + minor * 100 + patch
    assert proc.returncode == 1 and record["severity"] == "error"
    assert record["body_text"].startswith(f"WRONG VERSION: 41811 runs, {want} is pinned.")


def test_a_pin_that_cannot_be_found_says_so(tmp_path):
    root = tmp_path / "service"
    shutil.copytree(ROOT / "scripts", root / "scripts")
    (root / "docker-compose.yml").write_text('    image: "falkordb/falkordb:latest"\n')
    proc, record = _post(tmp_path, pin="", root=root)
    assert proc.returncode == 1 and record["severity"] == "error"
    assert record["body_text"].startswith("VERSION NOT CHECKED: no pinned version found")


@pytest.mark.parametrize("token,header", [("", False), ("  # none yet", False), ("s3cret", True), ('"s3cret"  # note', True)])
def test_the_record_carries_the_notify_token_when_there_is_one(tmp_path, token, header):
    _post(tmp_path, token=token)
    sent = (tmp_path / "calls.curl").read_text()
    assert ("X-Orion-Notify-Token: s3cret http" in sent) is header and ("X-Orion-Notify-Token" in sent) is header


def test_a_record_that_fails_is_said_and_does_not_fail_the_rebuild(tmp_path):
    proc, _ = _post(tmp_path, notify=7)
    assert proc.returncode == 0 and "NOT recorded" in proc.stderr


def test_no_counts_for_this_restart_is_a_failure_even_with_older_counts(tmp_path):
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "dump-41811-older.counts").write_text("a\t7\t7\nb\t7\t7\n")
    for marker, before in [("missing", None), ("copy", None)]:
        proc, record = _post(tmp_path, marker=marker, before=before)
        assert proc.returncode != 0 and "NOT CHECKED" in proc.stdout
        (tmp_path / "calls.curl").unlink()
        assert record["severity"] == "error"


@pytest.mark.parametrize("graphs,word", [("empty", "LOST"), ("crash", "NOT CHECKED"), ("down", "NOT CHECKED")])
def test_the_worst_losses_are_recorded_and_name_the_copy(tmp_path, graphs, word):
    proc, record = _post(tmp_path, graphs=graphs)
    assert proc.returncode != 0
    assert record["severity"] == "error" and word in record["body_text"] and "dump-41811-x.rdb" in record["body_text"]


def test_a_loss_is_not_forgotten_at_the_next_pull(tmp_path):
    proc, _ = _post(tmp_path, before="gone\t7\t7\n")
    assert proc.returncode != 0
    proc, copies = _run(tmp_path, wait=5)
    assert proc.returncode != 0 and copies == [] and "dump-41811-x.rdb" in proc.stderr
    (tmp_path / "backups" / "graphs-lost").unlink()
    proc, copies = _run(tmp_path, wait=5)
    assert proc.returncode == 0 and len(copies) == 1


def test_no_restart_is_not_recorded_as_one(tmp_path):
    proc, record = _post(tmp_path, started="t1")
    assert proc.returncode == 0 and record is None


def test_a_first_start_passes(tmp_path):
    proc, _ = _post(tmp_path, marker="none")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_a_rollback_is_checked_against_the_counts_of_the_copy_put_back(tmp_path):
    (tmp_path / "backups").mkdir()
    for name, data, counts in [("dump-41811-1", b"REDIS0013graphs", "a\t5\t5\n"), ("dump-42401-2", b"REDIS0015newer", "a\t9\t9\n")]:
        (tmp_path / "backups" / f"{name}.rdb").write_bytes(data)
        (tmp_path / "backups" / f"{name}.counts").write_text(counts)
    proc, _ = _run(tmp_path, state="stopped")
    assert proc.returncode == 0, proc.stderr
    copy, *_ = (tmp_path / "backups" / "this-restart").read_text().strip().split("\t")
    assert Path(copy).name.startswith("dump-stopped-rdb0013-")
    assert Path(copy + ".counts").read_text() == "a\t5\t5\n"


def test_a_failed_copy_leaves_no_note_from_an_earlier_restart(tmp_path):
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "this-restart").write_text("old\told\n")
    proc, _ = _run(tmp_path, status="err", wait=3)
    assert proc.returncode != 0 and not (tmp_path / "backups" / "this-restart").exists()


def test_the_test_graph_rule_is_the_atlas_rule():
    rule = re.search(r"^SCRATCH='(.+)'$", (ROOT / "scripts" / "post_rebuild.sh").read_text(), re.M).group(1)
    names = ["t_assertion_43", "t_refs_1", "t", "orion_bus_synapse_livetest2", "orion_bus_synapse_collapse_livetest", "tmp_x",
             "a_tests3", "smoke", "scratch1_b", "orion_substrate", "orion_worldview", "temporal", "graphiti_temporal",
             "orion_latest", "contest", "world", "orion_bus_synapse_damaged_2026_12_24"]
    assert {n for n in names if re.search(rule, n.lower())} == {n for n in names if is_scratch_graph(n)}


def test_the_running_logins_are_saved_for_the_restart(tmp_path):
    proc, _ = _run(tmp_path, wait=5)
    assert proc.returncode == 0, proc.stderr
    saved = (tmp_path / "data" / "users.acl").read_text()
    assert saved == "user default on nopass ~* &* +@all\nuser orion_explorer on #ab ~g -@all +graph.ro_query\n"
    assert (tmp_path / "backups" / "this-restart.logins").read_text() == "default\norion_explorer\n"


@pytest.mark.parametrize("logins", ["down", "readonly"])
def test_logins_that_cannot_be_saved_stop_the_rebuild(tmp_path, logins):
    proc, _ = _run(tmp_path, wait=5, logins=logins)
    assert proc.returncode != 0 and "left as it is" in proc.stderr
    assert not (tmp_path / "data" / "users.acl").exists() and not (tmp_path / "backups" / "this-restart").exists()


@pytest.mark.parametrize("before,after,explorer,gone", [
    ("default\norion_curiosity\n", "default orion_curiosity", "", None),
    ("default\norion_curiosity\n", "default", "", "orion_curiosity"),
    ("default\n", "default", "EXPLORER_FALKORDB_PASSWORD=x\n", "orion_explorer"),  # already gone before this restart
    ("default\norion_explorer\n", "default", "EXPLORER_FALKORDB_PASSWORD=x\n", "orion_explorer"),
    ("default\n", "default", "EXPLORER_FALKORDB_PASSWORD=\n", None),  # never set up
    (None, "default", "", None),
])
def test_a_login_that_is_gone_after_the_restart_fails_the_rebuild(tmp_path, before, after, explorer, gone):
    proc, record = _post(tmp_path, logins=before, after=after, explorer=explorer)
    assert (proc.returncode == 0) is (gone is None), proc.stdout + proc.stderr
    assert record["severity"] == ("error" if gone else "info")
    if gone:
        assert record["body_text"].startswith(f"LOGIN LOST: {gone}. No graph was lost.")
