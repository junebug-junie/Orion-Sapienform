"""Orion r2 on merged PR #4786: belief stamp honesty.

- which path the cap landed on (entity-injected window vs recency row);
- whether the cap ever added Orion chars to the rendered digest (a shorter reply lets another
  Orion line fit the budget);
- one stamp per turn when a turn ran the belief recall more than once;
- an author census over the replayed rows (issue #4805: a reply is Orion's by default).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from app import belief_authorship as ba
from app import continuity_authorship as ca
from app.chat_source_tagging import render_quoted_chat_text
from app.fusion import ENTITY_INJECTED_TAG, _stamp_rendered, pcr_fuse_belief_candidates
from app.profiles import get_profile
from orion.core.contracts.recall import MemoryItemV1

TS = 1_764_547_200.0
HUB = ca.author_tags(ca.USER) + ca.reply_author_tags({})
LONG = " ".join(f"Sentence number {i} about the cabinet fans and the heat." for i in range(40))


def _measure():
    path = Path(__file__).resolve().parents[3] / "scripts" / "measure_continuity_self_echo.py"
    spec = importlib.util.spec_from_file_location("measure_continuity_self_echo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _item(i, snippet, tags):
    return MemoryItemV1(id=f"t{i}", source="falkor_chat", snippet=snippet, ts=TS + i, tags=list(tags))


# --- 4: belief_path tags and per-path stamp ---------------------------------------------------


def test_bound_stamps_which_path_it_cut():
    inj = _item(0, f'ExactUserText: "q0 fans" OrionResponse: "{LONG}"', HUB + [ba.BELIEF_PATH_INJECTED_TAG])
    rec = _item(1, f'ExactUserText: "q1 fans" OrionResponse: "{LONG}"', HUB + [ba.BELIEF_PATH_RECENCY_TAG])
    _, stamp = ba.apply_belief_bound([inj, rec], max_share=0.25, floor_chars=280)
    assert stamp["bound_fired"] is True
    assert stamp["orion_lines_clamped_injected"] == 1 and stamp["orion_lines_clamped_recency"] == 1
    assert stamp["bound_fired_injected"] is True and stamp["bound_fired_recency"] is True
    _, only_rec = ba.apply_belief_bound([rec], max_share=0.25, floor_chars=280)
    assert only_rec["bound_fired_injected"] is False and only_rec["bound_fired_recency"] is True


def test_fusion_tags_injected_and_recency_chat_candidates():
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    base = {"source": "falkor_chat", "source_ref": "falkordb", "ts": TS, "score": 0.5}
    injected = {**base, "id": "inj", "uri": "inj", "text": render_quoted_chat_text("tell me about the fans", LONG, {}),
                "tags": ["falkor", "chat", "chatturn", ENTITY_INJECTED_TAG, *HUB], "meta": {"entity_terms": ["fans"]}}
    recency = {**base, "id": "rec", "uri": "rec", "text": render_quoted_chat_text("and the closet heat", LONG, {}),
               "tags": ["falkor", "chat", "chatturn", *HUB]}
    bundle, _ = pcr_fuse_belief_candidates(candidates=[injected, recency], profile=profile,
                                           retrieval_intent="open_loop", query_text="fans",
                                           entity_boost_map={"inj": 1.0})
    tags = {it.id: set(it.tags or []) for it in bundle.items}
    assert ba.BELIEF_PATH_INJECTED_TAG in tags["inj"] and ba.BELIEF_PATH_RECENCY_TAG not in tags["inj"]
    assert ba.BELIEF_PATH_RECENCY_TAG in tags.get("rec", {ba.BELIEF_PATH_RECENCY_TAG})
    stamp = bundle.stats.diagnostic["belief_authorship"]
    for key in ("orion_lines_clamped_injected", "orion_lines_clamped_recency", "bound_fired_injected",
                "bound_fired_recency", "orion_chars_rendered_if_bound_off", "bound_added_orion_chars"):
        assert key in stamp
    assert stamp["bound_added_orion_chars"] is False


def test_recency_only_digest_tags_recency():
    profile = dict(get_profile("chat.belief.open_loop.v1"))
    turn = {"id": "p", "source": "falkor_chat", "uri": "p", "ts": TS, "score": 0.5,
            "text": render_quoted_chat_text("retro sim earth", LONG, {}), "tags": ["falkor", "chat", "chatturn", *HUB]}
    bundle, _ = pcr_fuse_belief_candidates(candidates=[turn], profile=profile, retrieval_intent="open_loop",
                                           query_text="retro sim earth")
    assert ba.BELIEF_PATH_RECENCY_TAG in set(bundle.items[0].tags or [])
    stamp = bundle.stats.diagnostic["belief_authorship"]
    assert stamp["bound_fired_injected"] is False
    assert stamp["orion_lines_clamped_injected"] == 0


# --- 5: did the cap add Orion chars to what rendered -------------------------------------------


def _stamp_for(items):
    _, stamp = ba.apply_belief_bound(items, max_share=0.25, floor_chars=280)
    return stamp


def test_bound_added_orion_chars_when_a_cut_lets_another_orion_line_fit():
    a = _item(0, f'ExactUserText: "q0" OrionResponse: "{LONG}"', HUB)
    b = _item(1, f'ExactUserText: "q1" OrionResponse: "{LONG}"', HUB)
    capped, stamp = ba.apply_belief_bound([a, b], max_share=0.25, floor_chars=280)

    def render(its, emitted_out):
        # Stand-in budget: the uncapped lines are so long that only the first fits; the capped
        # lines are short enough that both fit.
        short = all(len(str(it.snippet)) < 600 for it in its)
        for it in (its if short else its[:1]):
            emitted_out.add(it.id)
        return ""

    emitted = set()
    render(capped, emitted)
    _stamp_rendered(stamp, capped, emitted, uncapped=[a, b], render=render)
    off = stamp["orion_chars_rendered_if_bound_off"]
    assert off == len(LONG)
    on = stamp["orion_reply_chars"] + stamp["orion_unprompted_chars"]
    assert (on > off) is stamp["bound_added_orion_chars"]


def test_bound_removed_orion_chars_is_not_flagged():
    a = _item(0, f'ExactUserText: "q0" OrionResponse: "{LONG}"', HUB)
    capped, stamp = ba.apply_belief_bound([a], max_share=0.25, floor_chars=280)

    def render(its, emitted_out):
        emitted_out.update(it.id for it in its)
        return ""

    emitted = set()
    render(capped, emitted)
    _stamp_rendered(stamp, capped, emitted, uncapped=[a], render=render)
    assert stamp["orion_chars_rendered_if_bound_off"] == len(LONG)
    assert stamp["bound_added_orion_chars"] is False


# --- 3: one stamp per corr_id -----------------------------------------------------------------


def test_belief_stamps_merge_two_rows_for_one_turn(monkeypatch):
    mod = _measure()
    first = {"schema": "belief_authorship.v1", "orion_reply_chars": 100, "user_chars": 50, "unknown_chars": 0,
             "floor_chars": 280, "max_share": 0.25, "allowance_chars": 280, "orion_cut_line_ids": ["x1"],
             "rendered_chat_lines": 2, "orion_lines_clamped": 1, "bound_fired": True, "over_allowance": False,
             "rendered_over_allowance": False, "bound_fired_injected": False, "bound_fired_recency": True,
             "orion_share": 0.66}
    second = {"schema": "belief_authorship.v1", "orion_reply_chars": 40, "user_chars": 60, "unknown_chars": 5,
              "floor_chars": 280, "max_share": 0.25, "allowance_chars": 280, "orion_cut_line_ids": ["x2", "x1"],
              "rendered_chat_lines": 1, "orion_lines_clamped": 0, "bound_fired": False, "over_allowance": False,
              "rendered_over_allowance": True, "bound_fired_injected": True, "bound_fired_recency": False,
              "orion_share": 0.4}
    sqls = []
    answers = iter([1, [{"c": "turn-1", "s": first}, {"c": "turn-1", "s": second}, {"c": "turn-2", "s": second}]])

    def _q(sql):
        sqls.append(sql)
        return next(answers)

    monkeypatch.setattr(mod, "_q", _q)
    got = mod._belief_stamps("2026-12-09T00:00", None)
    assert "order by created_at, id" in sqls[1]
    one = got["turn-1"]
    assert one["stamp_rows"] == 2 and got["turn-2"]["stamp_rows"] == 1
    assert one["orion_reply_chars"] == 140 and one["user_chars"] == 110 and one["unknown_chars"] == 5
    assert one["rendered_chat_lines"] == 3 and one["orion_lines_clamped"] == 1
    assert one["bound_fired"] is True and one["rendered_over_allowance"] is True
    assert one["bound_fired_injected"] is True and one["bound_fired_recency"] is True
    assert one["orion_share"] == round(140 / 250, 4)  # from the summed chars, not the last row
    assert one["floor_chars"] == 280 and one["max_share"] == 0.25  # settings are never summed
    assert one["allowance_chars"] == 560  # each digest's room, summed on purpose
    assert one["orion_cut_line_ids"] == ["x1", "x2"]


def test_belief_merge_keeps_none_when_no_row_judged():
    mod = _measure()
    a = {"over_allowance": None, "bound_fired": False, "user_chars": 0, "orion_reply_chars": 10}
    merged = mod._merge_belief_stamp(mod._merge_belief_stamp(None, a), dict(a))
    assert merged["over_allowance"] is None and merged["orion_share"] is None
    b = mod._merge_belief_stamp(mod._merge_belief_stamp(None, a), {**a, "over_allowance": False})
    assert b["over_allowance"] is False


def test_measure_script_reports_path_and_added_chars(monkeypatch):
    import contextlib
    import io
    import json
    import sys

    mod = _measure()
    stamp = {"bound_fired": True, "bound_fired_injected": True, "bound_fired_recency": False,
             "bound_added_orion_chars": True, "stamp_rows": 2}
    traces = [{"c": "a", "t": "2026-12-09T01:00:00", "cd": "", "bd": "", "stamp": None}]
    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-09T00:00", "--json"])
    monkeypatch.setattr(mod, "_q", lambda sql: traces if "harness_turn_trace" in sql else [])
    monkeypatch.setattr(mod, "_belief_stamps", lambda *a: {"a": stamp})
    monkeypatch.setattr(mod, "_governor_warning_lines", lambda *a: {k: 0 for k in mod.GOVERNOR_WARNINGS})
    monkeypatch.setattr(mod, "_governor_started_at", lambda *a: None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        mod.main()
    s = json.loads(buf.getvalue())["summary"]
    assert s["belief_turns_bound_fired_injected"] == 1 and s["belief_turns_bound_fired_recency"] == 0
    assert s["belief_turns_bound_added_orion_chars"] == 1 and s["belief_turns_multi_recall"] == 1


def test_measure_script_reports_belief_share_and_trace_gaps(monkeypatch):
    """Orion r3 q2/q3 on PR #4786: the live orion_share distribution and the deciding allowance term
    are printed, and a stamp with no harness_turn_trace row is a counted gap, not dropped."""
    import contextlib
    import io
    import json
    import sys

    mod = _measure()
    stamps = {
        "a": {"bound_fired": True, "allowance_from": "floor", "orion_share": 0.5, "rendered_chat_lines": 1},
        "b": {"bound_fired": True, "allowance_from": "floor", "orion_share": 0.62, "rendered_chat_lines": 1},
        "other": {"bound_fired": False, "allowance_from": "share", "orion_share": 0.1, "rendered_chat_lines": 0},
        "ghost": {"bound_fired": True, "allowance_from": "openings", "orion_share": 0.3, "rendered_chat_lines": 1,
                  "unknown_chars": 0},
    }
    traces = [{"c": c, "t": "2026-12-09T01:00:00", "cd": "", "bd": "", "stamp": None} for c in ("a", "b")]
    gap_sqls = []

    def _q(sql):
        if "correlation_id in (" in sql:
            gap_sqls.append(sql)
            return ["other"]
        return traces if "harness_turn_trace" in sql else []

    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-09T00:00", "--json"])
    monkeypatch.setattr(mod, "_q", _q)
    monkeypatch.setattr(mod, "_belief_stamps", lambda *a: stamps)
    monkeypatch.setattr(mod, "_governor_warning_lines", lambda *a: {k: 0 for k in mod.GOVERNOR_WARNINGS})
    monkeypatch.setattr(mod, "_governor_started_at", lambda *a: None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        mod.main()
    s = json.loads(buf.getvalue())["summary"]
    assert "'ghost'" in gap_sqls[0] and "'a'" not in gap_sqls[0]  # only stamps outside --workflow are looked up
    assert s["belief_stamps_total"] == 4 and s["belief_stamps_in_workflow"] == 2
    assert s["belief_stamps_other_workflow"] == 1 and s["belief_stamps_without_trace_row"] == 1
    assert s["belief_stamps_rendered_no_chat_line"] == 1
    assert s["belief_allowance_from"] == {"share": 0, "floor": 2, "openings": 1}
    assert s["belief_orion_share"] == {"n": 4, "mean": 0.38, "p50": 0.3, "p90": 0.62, "max": 0.62}
    belief = s["acceptance"]["belief"]
    assert belief["verdict"] == "pass" and belief["belief_stamps_total"] == 4
    assert belief["stamps_without_trace_row"] == 1


def test_dist_is_empty_safe_and_nearest_rank():
    mod = _measure()
    assert mod._dist([None, True])["n"] == 0
    assert mod._dist([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])["p90"] == 0.9
    assert mod._corr_ids_with_trace(["bad id'; drop"]) == set()


# --- 2: author census -------------------------------------------------------------------------


def test_author_census_counts_rows_by_class():
    rows = {
        "u1": {"p": "hi", "r": "hello", "m": {}},
        "u2": {"p": "", "r": "I noticed the fan.", "m": {"unsolicited": True}},
        "u3": {"p": "q", "r": "peer says", "m": {"external_responder": {"participant_id": "claude"}}},
        "u4": {"p": "q", "r": "npc", "m": {"external_room": {"platform": "aitown"}}},
    }
    got = ca.author_census([["u1", "u2", "card:x"], ["u3", "u4", "u1", "missing"]], rows)
    assert got["rows"] == 5 and got["non_chat_ids"] == 1
    assert got["reply_author"][ca.ORION_REPLY] == 1
    assert got["reply_author"][ca.ORION_UNPROMPTED] == 1
    assert got["reply_author"][ca.PEER] == 1
    assert got["reply_author"][ca.NPC] == 1
    assert got["reply_author"][ca.UNKNOWN] == 1
    assert got["line_author"][ca.USER] == 2 and got["line_author"][ca.ORION_UNPROMPTED] == 1
    assert got["line_author"][ca.NPC] == 1
    assert sum(got["reply_author"].values()) == got["rows"]


# --- Orion r1 on PR #4810, q6: path tags never lie ---------------------------------------------


def test_tag_recency_keeps_an_injected_tag():
    from app.fusion import _tag_recency

    cand = {"id": "x", "source": "falkor_chat", "tags": ["chat", ba.BELIEF_PATH_INJECTED_TAG]}
    assert _tag_recency(cand)["tags"] == ["chat", ba.BELIEF_PATH_INJECTED_TAG]
    plain = _tag_recency({"id": "y", "source": "falkor_chat", "tags": ["chat"]})
    assert plain["tags"] == ["chat", ba.BELIEF_PATH_RECENCY_TAG]


def test_untagged_chat_line_is_unknown_path_not_recency():
    line = _item(0, f'ExactUserText: "q0" OrionResponse: "{LONG}"', HUB)
    _, stamp = ba.apply_belief_bound([line], max_share=0.25, floor_chars=280)
    assert stamp["bound_fired"] is True
    assert stamp["orion_lines_clamped_unknown_path"] == 1 and stamp["bound_fired_unknown_path"] is True
    assert stamp["orion_lines_clamped_recency"] == 0 and stamp["bound_fired_recency"] is False


def test_a_row_on_both_paths_is_charged_to_injected():
    inj = _item(0, f'ExactUserText: "q0" OrionResponse: "{LONG}"', HUB + [ba.BELIEF_PATH_INJECTED_TAG])
    same_id_recency = MemoryItemV1(id="t0", source="falkor_chat", snippet=inj.snippet, ts=TS,
                                   tags=HUB + [ba.BELIEF_PATH_RECENCY_TAG])
    _, stamp = ba.apply_belief_bound([inj, same_id_recency], max_share=0.25, floor_chars=280)
    assert stamp["orion_lines_clamped_injected"] == stamp["orion_lines_clamped"]
    assert stamp["orion_lines_clamped_recency"] == 0 and stamp["bound_fired_recency"] is False



def test_belief_stamps_never_merge_across_profiles(monkeypatch):
    mod = _measure()
    a = {"orion_reply_chars": 100, "user_chars": 50, "allowance_chars": 280, "over_allowance": False}
    b = {"orion_reply_chars": 40, "user_chars": 60, "allowance_chars": 300, "over_allowance": True}
    answers = iter([1, [{"c": "t1", "p": "chat.belief.open_loop.v1", "s": a},
                        {"c": "t1", "p": "chat.belief.other.v1", "s": b},
                        {"c": "t2", "p": "chat.belief.open_loop.v1", "s": a},
                        {"c": "t2", "p": "chat.belief.open_loop.v1", "s": a}]])
    monkeypatch.setattr(mod, "_q", lambda sql: next(answers))
    got = mod._belief_stamps("2026-12-09T00:00", None)
    assert set(got) == {"t1#chat.belief.open_loop.v1", "t1#chat.belief.other.v1", "t2"}
    assert got["t1#chat.belief.other.v1"]["allowance_chars"] == 300 and got["t1#chat.belief.other.v1"]["over_allowance"] is True
    assert got["t2"]["stamp_rows"] == 2 and got["t2"]["orion_reply_chars"] == 200
    monkeypatch.setattr(mod, "_corr_ids_with_trace", lambda ids: set())
    census = mod._belief_stamp_census(got, [{"c": "t1"}, {"c": "t2"}])
    assert census["belief_turns_multi_profile"] == 1 and census["belief_stamps_total"] == 3
    assert census["belief_stamps_in_workflow"] == 3 and census["belief_stamps_without_trace_row"] == 0



def test_two_profile_turn_is_named_in_the_notes_not_silently_dropped(monkeypatch):
    import contextlib
    import io
    import json
    import sys

    mod = _measure()
    stamps = {"t1#chat.belief.open_loop.v1": {"bound_fired": True}, "t1#chat.belief.other.v1": {"bound_fired": False}}
    traces = [{"c": "t1", "t": "2026-12-09T01:00:00", "cd": "", "bd": "", "stamp": None}]
    monkeypatch.setattr(sys, "argv", ["m", "--since", "2026-12-09T00:00", "--json"])
    monkeypatch.setattr(mod, "_q", lambda sql: traces if "harness_turn_trace" in sql else [])
    monkeypatch.setattr(mod, "_belief_stamps", lambda *a: stamps)
    monkeypatch.setattr(mod, "_corr_ids_with_trace", lambda ids: set())
    monkeypatch.setattr(mod, "_governor_warning_lines", lambda *a: {k: 0 for k in mod.GOVERNOR_WARNINGS})
    monkeypatch.setattr(mod, "_governor_started_at", lambda *a: None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        mod.main()
    s = json.loads(buf.getvalue())["summary"]
    assert s["belief_turns_multi_profile_excluded_from_per_turn"] == 1
    assert s["belief_stamped_turns"] == 0 and s["belief_stamps_total"] == 2
    assert any("two belief profiles" in n for n in s["acceptance"]["notes"])
