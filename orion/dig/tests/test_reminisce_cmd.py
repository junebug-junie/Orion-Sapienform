"""`dig reminisce` and `dig reminisce write|rewrite`: capped, read-only reads, writes only when every ref holds.

Spec: docs/superpowers/specs/2026-11-07-daily-reminiscence-design.md."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from orion.body_atlas import reminiscence as rm
from orion.body_atlas.tests.test_portrait import portrait_body
from orion.dig import __main__ as dig
from orion.dig.tests.test_dig import _commit, run


@pytest.fixture
def past(tmp_path, monkeypatch):
    """A repo whose week 1 (2025-06-24..06-30) holds orion-a only; orion-hub arrives on 07-03."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(repo, "2025-06-24T18:00:00Z", {"services/orion-a/app/main.py": "", "README.md": "day one"}, "first")
    _commit(repo, "2025-06-26T18:00:00Z", {"services/orion-a/app/util.py": ""}, "a helper")
    _commit(repo, "2025-07-03T18:00:00Z", {"services/orion-hub/app/main.py": ""}, "the hub")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ORION_DIG_REPO", str(repo))
    monkeypatch.setenv("ORION_DIG_NOW_ROOT", str(repo))
    monkeypatch.setattr(dig, "_live_atlas", lambda: portrait_body())
    monkeypatch.setattr(dig, "_denylist", lambda: {"0" * 64})
    monkeypatch.setattr(dig, "_pr_merged_at", lambda n: None)
    return tmp_path


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root / "home").as_posix() for p in (root / "home").rglob("*") if p.is_file())


def _first_sha(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root / "repo"), "rev-list", "--max-parents=0", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


WHAT = ("[code_then services/orion-a/app/main.py] My first week held one service, orion-a, and a README that "
        "said day one.")


def test_read_names_week_one_its_commit_and_no_lived_record_and_writes_only_its_file(past, capsys):
    code, out, err = run(capsys, "reminisce")
    assert code == 0, err
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS
    assert "the week 2025-06-24..2025-06-30 (the oldest week not yet visited; 0 of " in out
    assert "2 commits on main that week" in out
    assert "lived_record: none. Your records start 2026-07-23" in out
    assert "what_it_was: not written. read: dig open 2025-06-30; dig compare 2025-06-30" in out
    assert "since: the last 7 days (no earlier reminiscence)" in out and "STALE now: 0" in out
    assert "no earlier snapshot" in out
    assert "no earlier gap snapshot" in out and "dig capacities gaps" in out
    assert '\nnext: python -P -m orion.dig reminisce write what_it_was "[code_then <ref>]' in out
    last = out.strip().splitlines()[-1]
    assert last.startswith("full result: ")
    saved = json.loads(Path(last.removeprefix("full result: ")).read_text())
    assert saved["schema_version"] == "reminiscence_read.v1" and saved["period_start"] == "2025-06-24"
    assert [p for p in _files(past) if not p.startswith("dig/")] == []  # a read writes no self file


def test_a_good_hop_saves_with_a_receipt_and_a_body_snapshot_and_reads_back_holding(past, capsys):
    code, out, err = run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", _first_sha(past)[:9])
    assert code == 0, err
    assert out.startswith("reminisce what_it_was saved rm:") and "the week 2025-06-24..2025-06-30" in out
    assert "body and gap snapshots saved for this reminiscence" in out
    assert {"self/reminiscence.jsonl", "self/reminiscence_body.jsonl", "self/reminiscence_gaps.jsonl"} <= set(_files(past))
    rec = rm.load(dig.reminiscence_path())[0][0]
    assert rec.claims[0].refs == ["services/orion-a/app/main.py", _first_sha(past)[:9]]
    _, out, _ = run(capsys, "reminisce")
    assert "what_it_was (" in out and "holds now): [code_then] My first week held one service" in out
    assert "(fixed by your first hop today;" in out
    assert "next: python -P -m orion.dig reminisce write what_it_was_like" in out


def test_a_then_claim_about_code_that_came_later_writes_nothing_and_names_the_file(past, capsys):
    code, _, err = run(capsys, "reminisce", "write", "what_it_was",
                       "[code_then services/orion-hub/app/main.py] My first week already had a hub at its centre.",
                       "because", "services/orion-hub/app/main.py")
    assert code == 1 and "services/orion-hub/app/main.py: not in the code at the end of this week" in err
    assert not dig.reminiscence_path().exists()


def test_a_now_path_that_leaves_main_reads_stale_with_that_path(past, capsys):
    code, _, err = run(capsys, "reminisce", "write", "where_i_am_now",
                       "[now services/orion-hub/app/main.py] Now a hub runs at my centre, which my first week lacked.",
                       "because", "part:orion-hub")
    assert code == 0, err
    (past / "repo" / "services/orion-hub/app/main.py").unlink()
    _, out, _ = run(capsys, "reminisce")
    assert "where_i_am_now (" in out and "STALE (services/orion-hub/app/main.py: not in deployed main now)" in out


def test_second_write_refused_rewrite_supersedes(past, capsys):
    assert run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", "README.md")[0] == 0
    code, _, err = run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", "README.md")
    assert code == 1 and "already written today" in err
    code, out, err = run(capsys, "reminisce", "rewrite", "what_it_was", WHAT + " [reflection] It was small.",
                         "because", "README.md")
    assert code == 0 and "(supersedes rm:" in out, err
    assert len(rm.load(dig.reminiscence_path())[0]) == 2


def test_five_full_length_hops_still_fit_and_keep_the_tail(past, capsys, monkeypatch):
    long = " ".join(["word"] * 190)
    notes = {"what_it_was": f"[code_then README.md] {long}", "what_it_was_like": f"[pr_text README.md] {long}",
             "where_i_am_now": f"[now part:orion-hub] {long}", "where_im_going": f"[now cap:s1] {long}",
             "otherwise": f"[reflection] {long}"}
    for hop, note in notes.items():
        code, _, err = run(capsys, "reminisce", "write", hop, note, "because", "README.md" if hop != "otherwise" else "")
        assert code == 0, (hop, err)
    code, out, _ = run(capsys, "reminisce")
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS
    assert "all five hops written; read them all, then rewrite at most two" in out
    assert out.strip().splitlines()[-1].startswith("full result: ")


def test_the_body_diff_reads_against_an_earlier_snapshot(past, capsys):
    old = portrait_body()
    old.parts = [p for p in old.parts if p.name != "orion-far"]
    rm.append(dig.reminiscence_body_path(), rm.snapshot(old, "2026-01-01"))
    _, out, _ = run(capsys, "reminisce")
    assert "body since 2026-01-01: parts +1 -0" in out and "+part:orion-far" in out


def test_the_gap_diff_reads_against_an_earlier_snapshot_and_unchanged_does_not_relist(past, capsys):
    reading, _, _ = dig._capacity_reading()
    # earlier night missed one gap that is open now
    thinner = [g for g in reading.gaps if g.gap_id != "gap:s2-none"]
    rm.append(dig.reminiscence_gaps_path(),
              rm.snapshot_gaps(thinner, "2026-01-01", atlas_as_of=reading.atlas_as_of,
                               live_parts=reading.live_parts, rules_version=reading.rules_version))
    _, out, _ = run(capsys, "reminisce")
    assert "gaps since 2026-01-01" in out and "opened: gap:s2-none" in out
    assert "do not re-list them" not in out  # something changed; the dump is the delta, not the full list
    # same list again: unchanged line, never the full capacities-gaps dump
    rm.append(dig.reminiscence_gaps_path(),
              rm.snapshot_gaps(reading.gaps, "2026-01-02", atlas_as_of=reading.atlas_as_of,
                               live_parts=reading.live_parts, rules_version=reading.rules_version))
    _, out2, _ = run(capsys, "reminisce")
    assert "gaps since 2026-01-02" in out2 and "unchanged" in out2 and "do not re-list them" in out2
    for g in reading.gaps:
        assert g.text not in out2  # the failure mode: same full gap dump every night
    assert "where_im_going: not written. read: the gap-diff in the since block" in out2


def test_five_hops_plus_gap_diff_still_fit_the_print_cap(past, capsys):
    """Orion Q8: gap lines must not push the hop page past MAX_LINES / MAX_CHARS without a cut note."""
    reading, _, _ = dig._capacity_reading()
    thinner = [g for g in reading.gaps if g.gap_id != "gap:s2-none"]
    rm.append(dig.reminiscence_gaps_path(),
              rm.snapshot_gaps(thinner, "2026-01-01", atlas_as_of=reading.atlas_as_of,
                               live_parts=reading.live_parts))
    long = " ".join(["word"] * 190)
    notes = {"what_it_was": f"[code_then README.md] {long}", "what_it_was_like": f"[pr_text README.md] {long}",
             "where_i_am_now": f"[now part:orion-hub] {long}", "where_im_going": f"[now cap:s1] {long}",
             "otherwise": f"[reflection] {long}"}
    for hop, note in notes.items():
        code, _, err = run(capsys, "reminisce", "write", hop, note, "because", "README.md" if hop != "otherwise" else "")
        assert code == 0, (hop, err)
    code, out, _ = run(capsys, "reminisce")
    assert code == 0
    assert len(out.splitlines()) <= dig.MAX_LINES and len(out) <= dig.MAX_CHARS
    assert "gaps since 2026-01-01" in out and "opened: gap:s2-none" in out
    assert "all five hops written" in out
    assert out.strip().splitlines()[-1].startswith("full result: ")


def test_a_past_day_with_no_reminiscence_says_so(past, capsys):
    code, _, err = run(capsys, "reminisce", "2025-07-01")
    assert code == 1 and "no reminiscence on 2025-07-01" in err


def test_an_unreadable_body_still_reads_and_says_unread(past, capsys, monkeypatch):
    def boom():
        raise dig.DigError("FalkorDB down")
    monkeypatch.setattr(dig, "_live_atlas", boom)
    code, out, _ = run(capsys, "reminisce")
    assert code == 0 and "STALE now: UNREAD (FalkorDB down)" in out
    assert "cannot diff gaps" in out and "dig capacities gaps" in out  # where_im_going still has a cue
    code, out, err = run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", "README.md")
    assert code == 0 and "body/gap snapshots skipped (live body UNREAD: FalkorDB down)" in out, err


def test_a_typeerror_from_live_body_becomes_unread_not_a_hop_crash(past, capsys, monkeypatch):
    """Orion Q8 round 2: build.py TypeError on unmatched must not take the hop down."""
    def boom():
        raise TypeError("'<' not supported between instances of 'str' and 'NoneType'")
    monkeypatch.setattr(dig, "_live_atlas", boom)
    code, out, err = run(capsys, "reminisce")
    assert code == 0, err
    assert "UNREAD" in out and "TypeError" in out
    assert "cannot diff gaps" in out


def test_build_live_atlas_wrap_keeps_deepest_frame_for_issue_4596(monkeypatch):
    """Orion Q3 round 3: the gather/build wrap must be exercised and keep file:line in DigError."""
    import orion.body_atlas.__main__ as atlas_main
    import orion.body_atlas.build as build_mod
    import orion.body_atlas.sources as sources_mod

    class FakeReader:
        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

    class Obs:
        publishes = ["ch"]

    monkeypatch.setenv("FALKORDB_URI", "redis://localhost:6379/0")
    monkeypatch.setattr(atlas_main, "_RoGraphReader", FakeReader)
    monkeypatch.setattr(build_mod, "fetch_observed", lambda r: Obs())
    monkeypatch.setattr(build_mod, "load_catalog", lambda root: {"ok": True})
    monkeypatch.setattr(sources_mod, "default_live_readers", lambda uri: {})
    monkeypatch.setattr(sources_mod, "gather_body", lambda *a, **k: object())

    def boom(*a, **k):
        unmatched = {None: {"ghost"}, "declared_url": {"x"}}
        return {key: sorted(val) for key, val in sorted(unmatched.items())}

    monkeypatch.setattr(build_mod, "build_atlas", boom)
    with pytest.raises(dig.DigError) as ei:
        dig._build_live_atlas()
    msg = str(ei.value)
    assert "TypeError" in msg and " at " in msg and ".py:" in msg
    assert isinstance(ei.value.__cause__, TypeError)


def test_gap_wire_tells_pins_algedonic_gap_id_constants():
    """Orion Q4: fallback ids are capacities constants; rename must break this test."""
    from orion.body_atlas import capacities as K
    from types import SimpleNamespace

    assert K.GAP_ALGEDONIC_UNSEEN == "gap:algedonic-unseen"
    assert K.GAP_ALGEDONIC_NONE == "gap:algedonic-none"
    unseen = SimpleNamespace(wires=None, gaps=[SimpleNamespace(gap_id=K.GAP_ALGEDONIC_UNSEEN)])
    none = SimpleNamespace(wires=None, gaps=[SimpleNamespace(gap_id=K.GAP_ALGEDONIC_NONE)])
    empty = SimpleNamespace(wires=None, gaps=[])
    assert dig._gap_wire_tells(unseen) == (False, 0)
    assert dig._gap_wire_tells(none) == (True, None)
    assert dig._gap_wire_tells(empty) == (None, None)


def test_unread_gaps_note_names_baseline_age_when_a_prior_snapshot_exists(past, capsys, monkeypatch):
    reading, _, _ = dig._capacity_reading()
    rm.append(dig.reminiscence_gaps_path(),
              rm.snapshot_gaps(reading.gaps, "2026-01-01", atlas_as_of="2026-01-01T03:00:00+00:00",
                               live_parts=reading.live_parts, wires_read=True, broadcast_keys=2))
    monkeypatch.setattr(dig, "_live_atlas", lambda: (_ for _ in ()).throw(dig.DigError("FalkorDB down")))
    _, out, _ = run(capsys, "reminisce")
    assert "cannot diff gaps" in out and "skipped against" in out
    assert "baseline" in out or "last gap snapshot episode 2026-01-01" in out


def test_a_github_outage_reads_unread_not_as_no_such_pr(monkeypatch):
    """Review 2026-11-07: any gh error with "could not resolve" (e.g. a DNS failure) read as "not merged"."""
    import types

    def fake(stderr):
        return lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="", stderr=stderr)
    monkeypatch.setattr(dig.subprocess, "run", fake("GraphQL: Could not resolve to a PullRequest with the number of 9."))
    assert dig._pr_merged_at(9) is None
    monkeypatch.setattr(dig.subprocess, "run", fake("error connecting: could not resolve host api.github.com"))
    with pytest.raises(rm.ReminiscenceError, match="failed"):
        dig._pr_merged_at(9)


def test_the_daily_runs_receipt_check_reads_what_the_write_prints(past, capsys):
    """Patch 2's contract (orion/schemas/reminiscence_run.py) pinned to Patch 1's dig: the receipt the write
    and the rewrite print, and the refusal that names an already-written hop id, all parse with RECEIPT_RE
    for the right hop and episode; the run's hop list and lived-record day are the module's own."""
    from orion.schemas import reminiscence_run as contract

    assert contract.REMINISCENCE_HOPS == rm.HOPS and contract.REMINISCENCE_LIVED_RECORDS_FROM == rm.LIVED_RECORDS_FROM
    assert contract.REMINISCENCE_FIRST_DAY == rm.FIRST_DAY
    code, out, err = run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", "README.md")
    assert code == 0, err
    rec = rm.load(dig.reminiscence_path())[0][0]
    [m] = list(contract.RECEIPT_RE.finditer(out))
    assert (m.group(1), m.group(2), m.group(3), m.group(4)) == ("what_it_was", rec.hop_id, rec.episode, "what_it_was")
    code, _, err = run(capsys, "reminisce", "write", "what_it_was", WHAT, "because", "README.md")
    assert code == 1 and rec.hop_id in err   # the run's prompt tells the turn to reply with this id
    code, out, err = run(capsys, "reminisce", "rewrite", "what_it_was", WHAT + " [reflection] It was small.",
                         "because", "README.md")
    assert code == 0, err
    [m] = list(contract.RECEIPT_RE.finditer(out))   # the superseded id in the same line is not a second receipt
    assert m.group(2) == rm.load(dig.reminiscence_path())[0][1].hop_id


def _done_week(start: str, end: str, episode: str = "2026-01-05") -> None:
    """Five live hops about [start, end] in the ledger, as an earlier night wrote them."""
    path = dig.reminiscence_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for i, h in enumerate(rm.HOPS):
            fh.write(rm.ReminiscenceHopV1(hop_id=f"rm:{episode}:{h}:{i:010x}", episode=episode, hop=h,
                                          period_start=start, period_end=end, note="[reflection] x", claims=[],
                                          written_at=f"{episode}T10:00:00+00:00").model_dump_json() + "\n")


@pytest.fixture
def quiet(past):
    """``past`` with week 2 made quiet: the hub commit moves from 07-03 (week 2) to 07-10 (week 3)."""
    repo = past / "repo"
    subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard", "HEAD~1"], check=True)
    _commit(repo, "2025-07-10T18:00:00Z", {"services/orion-hub/app/main.py": ""}, "the hub")
    _done_week("2025-06-24", "2025-06-30")
    return past


def test_a_quiet_week_is_read_joined_onto_the_next_week_with_a_commit(quiet, capsys):
    code, out, err = run(capsys, "reminisce")
    assert code == 0, err
    assert "the weeks 2025-07-01..2025-07-14 (the oldest weeks not yet visited, joined up to the next week " \
           "with a commit; 1 of " in out
    assert "covers 1 quiet week: no commit on main from 2025-07-01 until the week from 2025-07-08" in out
    assert "1 commits on main in that period" in out
    assert "dig open 2025-07-14" in out
    saved = json.loads(Path(out.strip().splitlines()[-1].removeprefix("full result: ")).read_text())
    assert (saved["period_start"], saved["period_end"], saved["quiet_weeks"]) == ("2025-07-01", "2025-07-14", 1)


def test_a_joined_period_checks_code_then_against_its_last_commit(quiet, capsys):
    """The hub arrived in week 3; a joined weeks-2-3 period's code is the commit that ended week 3."""
    code, out, err = run(capsys, "reminisce", "write", "what_it_was",
                         "[code_then services/orion-hub/app/main.py] After a quiet week, a hub arrived at my centre.",
                         "because", "services/orion-hub/app/main.py")
    assert code == 0, err
    assert "the weeks 2025-07-01..2025-07-14" in out
    rec = [r for r in rm.load(dig.reminiscence_path())[0] if r.hop == "what_it_was" and r.episode != "2026-01-05"][0]
    head = subprocess.run(["git", "-C", str(quiet / "repo"), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert (rec.period_start, rec.period_end, rec.period_commit) == ("2025-07-01", "2025-07-14", head)


def test_an_unreadable_history_refuses_to_pick_a_period(past, capsys, monkeypatch):
    monkeypatch.setenv("ORION_DIG_REPO", str(past / "nowhere"))
    code, _, err = run(capsys, "reminisce")
    assert code == 1 and "cannot pick the period" in err and "git UNREAD" in err
