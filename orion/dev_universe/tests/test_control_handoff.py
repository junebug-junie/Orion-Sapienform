"""Handoff page validation and the tangent reducer."""

from __future__ import annotations

import pytest

from orion.dev_universe.control import handoff as H
from orion.dev_universe.control import tangents as T

SID = "11111111-2222-3333-4444-555555555555"


def page(suggested="- new: Retry the Hub tab on 502 — transcript:abc-1#u-2", drop=None):
    secs = {"Doing": "building", "Done (with evidence: commit, test, PR)": "commit abc", "Open": "nothing",
            "Suggested but not done": suggested, "Read first": "spec"}
    body = "".join(f"## {k}\n{v}\n\n" for k, v in secs.items() if k != drop)
    return f"---\nlineage: lin-1\nfrom_session: {SID}\nto_session: pending\nwritten_at: x\nworktree: /tmp\nprs: [4170, 4171]\n---\n{body}"


def test_a_good_page_parses():
    p = H.validate(page())
    assert p["meta"]["prs"] == [4170, 4171] and p["meta"]["lineage"] == "lin-1"
    assert p["tangents"] == [{"op": "new", "title": "Retry the Hub tab on 502", "source": "abc-1#u-2", "subs": []}]


@pytest.mark.parametrize("section", H.SECTIONS)
def test_a_missing_section_is_refused_with_its_name(section):
    with pytest.raises(H.HandoffError, match="missing section"):
        H.validate(page(drop=section))


def test_tangent_line_shapes():
    lines = ["- new: A", "  - sub: A1 — transcript:s#u", "- t-3f9a1c: B (agree)", "  - sub: B1", ""]
    items = H.parse_tangent_lines(lines)
    assert [i["op"] for i in items] == ["new", "second"]
    assert items[0]["subs"] == [{"title": "A1", "source": "s#u"}]
    assert items[1]["id"] == "t-3f9a1c" and items[1]["subs"][0]["title"] == "B1"


@pytest.mark.parametrize("bad", ["- an idea with no marker", "  - sub: orphan", "- t-XYZ: bad id", "* new: star"])
def test_a_line_that_does_not_parse_is_refused(bad):
    with pytest.raises(H.HandoffError):
        H.validate(page(suggested=bad))


def test_seconding_needs_an_open_id():
    with pytest.raises(H.HandoffError, match="not an open tangent"):
        H.validate(page(suggested="- t-aaaaaa: x"), open_ids={"t-bbbbbb"})
    assert H.validate(page(suggested="- t-aaaaaa: x"), open_ids={"t-aaaaaa"})["tangents"][0]["id"] == "t-aaaaaa"


def test_too_long_or_no_frontmatter_is_refused():
    with pytest.raises(H.HandoffError, match="limit"):
        H.validate(page() + "x" * H.MAX_PAGE_BYTES)
    with pytest.raises(H.HandoffError, match="frontmatter"):
        H.validate("## Doing\n")


def test_template_validates_and_its_comment_is_ignored(tmp_path):
    text = H.render_template(lineage="lin-1", from_session=SID, written_at="now", worktree="/tmp", prs=[1],
                             open_tangents=[{"id": "t-abcdef", "title": "old idea", "parent": None}])
    assert "t-abcdef: old idea" in text
    for s in H.SECTIONS:
        assert f"## {s}" in text
    assert H.validate(text, open_ids=set())["tangents"] == []  # listed open tangents are not seconded
    assert H.next_page_path(tmp_path, "lin-1") == tmp_path / "handoff" / "lin-1" / "1.md"


def test_assign_ids_rewrites_new_and_sub_lines_in_order():
    text = page(suggested="- new: A\n  - sub: A1\n- t-3f9a1c: B\n  - sub: B1\n- new: C")
    out = H.assign_ids(text, ["t-111111", "t-222222", "t-333333", "t-444444"])
    assert "- t-111111: A\n  - t-222222: A1\n- t-3f9a1c: B\n  - t-333333: B1\n- t-444444: C" in out
    assert "- new:" not in out and "- sub:" not in out
    # The rewritten page still parses: every line is now a second of a known id.
    got = H.validate(out)["tangents"]
    assert [(t["op"], t.get("id")) for t in got] == [("second", "t-111111"), ("second", "t-222222"),
                                                      ("second", "t-3f9a1c"), ("second", "t-333333"),
                                                      ("second", "t-444444")]


def test_assign_ids_ignores_a_heading_inside_a_comment():
    # validate ignores the comment, so the '## Read first' inside it does not end the section.
    sug = "<!--\n## Read first\n- new: in a comment\n-->\n- new: real idea"
    text = page(suggested=sug)
    assert [t["title"] for t in H.validate(text)["tangents"]] == ["real idea"]
    out = H.assign_ids(text, ["t-111111"])
    assert "- t-111111: real idea" in out and "- new: in a comment" in out


def test_page_cap_is_bytes_not_twenty_thousand_chars():
    assert H.validate(page(suggested="- new: " + "x" * 30_000))  # was refused at 20,000 characters
    with pytest.raises(H.HandoffError, match="bytes"):
        H.validate(page(suggested="- new: " + "é" * 33_000))  # 66,000 bytes


def test_lineage_of_follows_the_handoff():
    events = [{"kind": "handoff", "lineage": "lin-1", "spawn_id": "sp-1", "from_session": "a"},
              {"kind": "session_bound", "spawn_id": "sp-1", "session_id": "b"}]
    assert H.lineage_of(events, "b") == "lin-1"
    assert H.lineage_of(events, "zzz") == "zzz"


def _ev(kind, tid, **kw):
    return {"kind": kind, "tangent_id": tid, "at": kw.pop("at", "2026-12-09T00:00:00+00:00"), **kw}


def test_reducer_new_second_sub_and_each_resolution():
    events = [
        _ev("tangent_parked", "t-aaaaaa", title="A", session_id="s1", lineage="L", source="s1#u1"),
        _ev("tangent_seconded", "t-aaaaaa", session_id="s2", lineage="M", source="s2#u9"),
        _ev("tangent_seconded", "t-aaaaaa", session_id="s2"),  # a repeat adds nothing
        _ev("tangent_parked", "t-bbbbbb", title="A1", parent="t-aaaaaa", session_id="s1", lineage="L"),
        _ev("tangent_parked", "t-cccccc", title="C", session_id="s3"),
        _ev("tangent_parked", "t-dddddd", title="D", session_id="s3"),
    ]
    st = T.reduce(events)
    a = st["t-aaaaaa"]
    assert a["parked_by"] == ["s1", "s2"] and a["sources"] == ["s1#u1", "s2#u9"] and a["lineages"] == ["L", "M"]
    assert st["t-bbbbbb"]["parent"] == "t-aaaaaa"
    assert [t["id"] for t in T.open_tangents(st, "L")] == ["t-aaaaaa", "t-bbbbbb"]
    st = T.reduce(events + [
        _ev("tangent_resolved", "t-aaaaaa", how="built", ref=4807, actor="juniper"),
        _ev("tangent_resolved", "t-cccccc", how="filed", ref="#4900"),
        _ev("tangent_resolved", "t-dddddd", how="killed", ref="duplicate of the Hub retry"),
    ])
    assert st["t-aaaaaa"]["status"] == "resolved" and st["t-aaaaaa"]["resolution"]["ref"] == 4807
    assert st["t-bbbbbb"]["status"] == "open" and st["t-bbbbbb"]["parent"] is None  # sub stays, parent cleared
    assert st["t-cccccc"]["resolution"]["ref"] == 4900
    assert st["t-dddddd"]["resolution"]["how"] == "killed"


def test_empty_kill_reason_and_bad_numbers_are_refused():
    for how, ref in [("killed", ""), ("killed", "   "), ("killed", None), ("built", "abc"), ("filed", 0),
                     ("built", True), ("merged", 1)]:
        with pytest.raises(ValueError):
            T.check_resolution(how, ref)
    st = T.reduce([_ev("tangent_parked", "t-aaaaaa", title="A"), _ev("tangent_resolved", "t-aaaaaa", how="killed", ref="")])
    assert st["t-aaaaaa"]["status"] == "open"


def test_new_id_shape_and_uniqueness():
    tid = T.new_id(set())
    assert T.TANGENT_ID_RE.match(tid)
    seq = iter(["aaaaaa", "aaaaaa", "bbbbbb"])
    assert T.new_id({"t-aaaaaa"}, rand=lambda n: next(seq)) == "t-bbbbbb"
