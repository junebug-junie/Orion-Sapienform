from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from orion.situational import face_names as fn

TZ = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 25, 2, 0, tzinfo=timezone.utc)   # 7 pm on the 24th in Denver


def test_names_say_where_when_and_how():
    rows = [{"person_label": "Rowan", "stream_id": "walkway", "top_clue": "face", "ended_at": NOW - timedelta(minutes=20)},
            {"person_label": "Ash", "stream_id": "carbon", "top_clue": "face_enlarged", "ended_at": NOW - timedelta(minutes=2)}]
    assert fn.names_line(rows, NOW, TZ) == (
        "People your cameras knew by their face: Ash at the laptop, last seen 6:58 pm (from a small face); "
        "Rowan on the walkway, last seen 6:40 pm (from the face).")
    assert fn.names_line([], NOW, TZ) is None


def test_a_correction_says_what_was_told_and_what_is_true_and_counts_the_rest():
    row = {"said_label": "Rowan", "true_label": "Ash", "stream_id": "doorbell", "seen_at": NOW - timedelta(days=3)}
    line = fn.corrections_line([row, {**row, "true_label": None}] + [row] * 4, NOW, TZ)
    assert "at 7:00 pm on December 21 at the door your cameras took somebody for Rowan. Juniper says it was Ash" in line
    assert "Juniper says it was somebody else" in line and "and 3 more" in line


class _Conn:
    def __init__(self, fail): self.fail = fail
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, *a):
        if self.fail:
            raise RuntimeError("no grant")
        return []


class _Engine:
    def __init__(self, fail=False): self.fail = fail
    def connect(self): return _Conn(self.fail)


def test_a_failed_read_is_not_a_quiet_one():
    assert fn.fetch_face_names(None, now=NOW, tz=TZ).status == "unread"
    assert fn.fetch_face_names(_Engine(fail=True), now=NOW, tz=TZ) == fn.FaceNames((), "unread")
    assert fn.fetch_face_names(_Engine(), now=NOW, tz=TZ) == fn.FaceNames((), "quiet")


def test_a_silent_camera_and_a_name_never_told_stay_out_of_the_query():
    assert "NOT b.shadow" in str(fn.NAMES_SQL) and "revoked_at IS NULL" in str(fn.NAMES_SQL)
    assert "vision_name_correction" in str(fn.NAMES_SQL)      # behaviour: test_vision_belief.py, on real Postgres
    assert "was_told" in str(fn.CORRECTIONS_SQL) and "withdrawn_at IS NULL" in str(fn.CORRECTIONS_SQL)


def test_no_raw_word_reaches_the_turn():
    from pathlib import Path

    import yaml

    row = {"person_label": "Ash", "stream_id": "porch_eye", "top_clue": "face_v9", "ended_at": NOW}
    assert fn.names_line([row], NOW, TZ).endswith("Ash at another camera, last seen 7:00 pm (from a picture).")
    streams = yaml.safe_load((Path(__file__).resolve().parents[3] / "config/vision_frame_router.yaml").read_text())["streams"]
    assert set(streams) - {"orion-body"} <= set(fn.PLACES)      # orion-body is the camera on Orion's car


def test_the_turn_reads_the_lines_on_every_path_of_the_room_read(monkeypatch):
    """The room has nothing to say, and the lines still reach the perception context."""
    import asyncio

    from orion.schemas.situation import SituationDiagnosticsV1
    from orion.situational import context as situation
    from orion.situational.tests.test_camera_eyes import _brief_text, _cfg, _stub

    _stub(monkeypatch, None)
    monkeypatch.setattr(situation, "fetch_face_names", lambda *a, **k: fn.FaceNames(("Names line.", "Wrong line."), "names=1 corrections=1"))
    diag = SituationDiagnosticsV1()
    ctx = asyncio.run(situation._build_perception_context(_cfg(perception_enabled=True, street_stream_ids=["walkway"]), diag))
    assert not ctx.available and "- Names line. Wrong line.\n" in _brief_text(ctx)
    assert diag.provider_status["perception_face_names"] == "names=1 corrections=1"


def test_the_brief_keeps_the_ids_of_the_names_it_says_and_of_no_other(monkeypatch):
    """temporal_self's name_told reads this list as what a turn carried (services/orion-durable-runs/app/temporal_self_sources.py)."""
    import asyncio

    from orion.schemas.situation import SituationDiagnosticsV1
    from orion.situational import context as situation
    from orion.situational.tests.test_camera_eyes import _brief_text, _cfg, _stub

    rows = [{"belief_id": f"b{i}", "visit_id": f"v{i}", "visit_kind": "story", "person_label": f"Person{i}", "stream_id": "walkway", "top_clue": "face",
             "ended_at": NOW - timedelta(minutes=i)} for i in range(6)]

    class Row:
        def __init__(self, row): self._mapping = row

    class Conn(_Conn):
        def execute(self, sql, *a): return [Row(r) for r in rows] if sql is fn.NAMES_SQL else []

    class Engine:
        def connect(self): return Conn(False)

    named = fn.fetch_face_names(Engine(), now=NOW, tz=TZ)
    assert [t["belief_id"] for t in named.told] == ["b0", "b1", "b2", "b3"]          # the line has room for four
    assert all((t["person_label"] in named.lines[0]) for t in named.told) and "Person4" not in named.lines[0]

    _stub(monkeypatch, None)
    monkeypatch.setattr(situation, "fetch_face_names", lambda *a, **k: named)
    diag = SituationDiagnosticsV1()
    asyncio.run(situation._build_perception_context(_cfg(perception_enabled=True, street_stream_ids=["walkway"]), diag))
    assert [t.visit_id for t in diag.face_names_told] == ["v0", "v1", "v2", "v3"]


def test_a_cut_line_told_only_the_names_that_arrived_whole():
    from types import SimpleNamespace

    from orion.schemas.situation import FaceNameToldV1, SituationDiagnosticsV1
    from orion.situational import context as situation

    # "Ash" is also the start of the second label, and the third holds the sign an entry ends with
    labels = ["Ash", "Ashley", "Kim (tall)"]
    line = fn.names_line([{"person_label": p, "stream_id": "walkway", "top_clue": "face", "ended_at": NOW - timedelta(minutes=i)}
                          for i, p in enumerate(labels)], NOW, TZ)
    entries = [line.index(f"{p} on the walkway") for p in labels]
    whole = [line.index(")", at + len(p)) + 1 for at, p in zip(entries, labels)]

    def told(compact, line=line):
        diag = SituationDiagnosticsV1(provider_status={"perception_face_names": "names=3"}, face_names_told=[
            FaceNameToldV1(belief_id=p, visit_id="v", visit_kind="story", person_label=p, stream_id="walkway", last_seen_at=NOW) for p in labels])
        situation._note_cut_face_names(SimpleNamespace(perception=SimpleNamespace(face_names=line), diagnostics=diag),
                                       SimpleNamespace(compact_text=compact))
        return [t.person_label for t in diag.face_names_told], diag.provider_status["perception_face_names"]

    assert told(f"- {line}\n") == (labels, "names=3")
    assert told("a full brief") == ([], "names=3 cut")
    for cut in range(len(line)):
        assert told(f"Situation:\n- {line[:cut]}…") == ([p for p, end in zip(labels, whole) if end <= cut], "names=3 cut"), line[:cut]
    # another line of the same brief says the names: that is not this line telling them
    assert told(f"- Street: Ash (named by Juniper) walked by.\n- {fn.WRONG}at 7:00 pm on the walkway your cameras took somebody for Ashley.\n"
                f"- {line[:entries[0]]}…") == ([], "names=3 cut")
    # only the corrections after it were cut: every name did arrive
    assert told(f"- {line} Names your cam", f"{line} {fn.WRONG}at 7:00 pm.") == (labels, "names=3 cut")


def test_a_game_turn_gets_no_names_and_no_cached_brief_that_has_them(monkeypatch):
    """Whoever plays reads the reply (orion/hub/turn_orchestrator.py sets leave_names_out)."""
    import asyncio
    from types import SimpleNamespace

    from orion.situational import context as situation
    from orion.situational.tests.test_camera_eyes import _stub

    _stub(monkeypatch, None)
    monkeypatch.setattr(situation, "fetch_face_names", lambda *a, **k: fn.FaceNames(("Names line.",), "names=1 corrections=0"))
    monkeypatch.setattr(situation, "_SITUATION_CACHE", {})
    cfg = situation.hub_settings_to_runtime_namespace(SimpleNamespace(**{
        f"ORION_SITUATION_{k}_ENABLED": False for k in ("WEATHER", "AFFECT", "CURIOSITY", "REVERIE", "CABINET")}))
    cfg.orion_situation_runtime_enabled = False

    def build(**ctx):
        return asyncio.run(situation.build_situation_for_ctx({"session_id": "s", **ctx}, cfg))

    assert "Names line." in build()[1]["compact_text"]
    brief, fragment = build(leave_names_out=True)
    assert "Names line." not in fragment["compact_text"] and not brief["perception"]["face_names"]
    assert brief["diagnostics"]["provider_status"]["perception_face_names"] == "left out" and brief["diagnostics"]["face_names_told"] == []
    assert "Names line." in build()[1]["compact_text"]
