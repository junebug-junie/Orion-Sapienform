import json
import stat
from collections import Counter
from datetime import datetime

import pytest

from orion.memory.hunch import days


def test_invented_days_are_interleaved_and_every_answer_comes_before_its_probe():
    docs, probes = days.build_invented()
    when = {d["id"]: d["at"] for d in docs}
    assert len(docs) == 220 and Counter(p["kind"] for p in probes) == {"back": 60, "echo": 60, "none": 20}
    for p in probes:
        assert all(when[g] < p["at"] for g in p["gold"])
        assert len(days.visible(docs, p)) == 220
    # Threads overlap: most messages are followed by one from another thread.
    order = [d["id"].split("-")[0] for d in docs]
    assert sum(a != b for a, b in zip(order, order[1:])) > 0.9 * len(order)
    open_days = Counter(at[:10] for i, at in when.items() if i.startswith("s"))
    assert sum(n >= 3 for n in open_days.values()) >= 20
    assert days.build_invented() == (docs, probes)


def test_a_probe_never_sees_itself_or_later_messages():
    docs = [{"id": i, "at": f"2031-01-0{d}T00:00:00+00:00", "text": i}
            for i, d in (("a", 1), ("b", 2), ("same moment", 2), ("c", 3))]
    probe = {"id": "b", "at": "2031-01-02T00:00:00+00:00"}
    assert [d["id"] for d in days.visible(docs, probe)] == ["a"]


def _rows(n):
    return [{"id": f"r{i}", "at": f"2031-02-{1 + i // 4:02d}T{8 + i % 4:02d}:00:00", "session": "x" if i % 2 else "y",
             "text": f"message  {i}", "reply": f"answer {i}"} for i in range(n)]


def test_real_rows_cluster_by_day_and_take_context_from_their_own_session():
    docs, probes = days.real_from_rows(_rows(40), n_probes=10)
    assert len(docs) == 40 and [p["id"] for p in probes] == [f"r{i}" for i in range(30, 40)]
    last = probes[-1]                       # r39: 11:00, session x; r37 (09:00) is the only one within 6 h
    assert last["cluster"] == "2031-02-10"
    assert last["context"] == [{"user": "message 37", "orion": "answer 37"}]


def test_the_first_message_is_never_a_probe():
    assert len(days.real_from_rows(_rows(5))[1]) == 4


def test_private_files_are_owner_only_and_refused_inside_a_checkout(tmp_path):
    path = tmp_path / "out" / "x.jsonl"
    path.parent.mkdir()
    path.write_text("old")
    path.chmod(0o644)
    days.write_private(path, [{"a": 1}])
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and days.read_jsonl(path) == [{"a": 1}]
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(ValueError, match="git checkout"):
        days.write_private(tmp_path / "repo" / "deep" / "x.jsonl", [])


def test_the_real_read_passes_the_read_only_door():
    from scripts.orion_sql_read import check

    assert check(days.real_sql()).startswith("select json_build_object")


def test_invented_text_says_it_is_invented():
    raw = json.loads(days.INVENTED.read_text())
    assert "Invented" in raw["note"]
    assert all(len(s["thread"]) == 3 for s in raw["stories"])
    assert datetime.fromisoformat(days.build_invented()[0][0]["at"]).year == 2031
