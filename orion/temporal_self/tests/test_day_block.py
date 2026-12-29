"""Patch 4: the closed-day block for Orion's Day letter, byte-exact on the real 2026-10-09 record."""
from __future__ import annotations

import re

from orion.schemas.temporal_self import DAY_BLOCK_MAX_CHARS
from orion.temporal_self.day_block import render_closed_day_block
from orion.temporal_self.tests.patch4_fixtures import day_1009

BLOCK_1009 = """Closed day 2026-10-09 (America/Denver, midnight to midnight), as recorded at close, 2026-10-10 00:00 local: rows that arrived later are not in it. 291 arcs: 49 attention, 2 conversation, 8 curiosity, 2 sleep, 2 concern, 184 reverie, 44 interoception [day:2026-10-09].
Talked with Juniper: 15:00 [arc:2545de72655edb66]; 18:08 [arc:b320b6c7e1308151].
Attention, most time first:
- Harness closure prediction error: 2 h 15 min over 11 arcs [day:2026-10-09]; longest 39 min, 3 returns [arc:2ce0b486a356bbd2].
- Execution prediction error: 2 h 14 min over 16 arcs [day:2026-10-09]; longest 31 min, 3 returns [arc:7bf5c22449afc56d].
- Chat prediction error: 1 h 17 min over 8 arcs [day:2026-10-09]; longest 19 min, 3 returns [arc:e5f240a28cd2b208].
- Codebase prediction error: 53 min over 7 arcs [day:2026-10-09]; longest 14 min, 0 returns [arc:fda9750a570168c3].
- Route prediction error: 23 min over 4 arcs [day:2026-10-09]; longest 16 min, 1 return [arc:f6ddd30f4a7edd2b].
Curiosity runs (8):
- 10-08 13:56, 20 h 35 min (process longer than 4 h: its start column may predate a stall or retry) [arc:a6e49188fd4f7fa1].
- 08:05, 51 min [arc:9d0862f139025ffb].
- 08:58, 55 min [arc:d3a03f7df915be41].
- 10:31, 34 min [arc:6f9949a7b73969e3].
- 11:06, 27 min [arc:3909798274bc18f6].
- 12:29, 1 h [arc:8fb365f64dbea05c].
- 13:29, 1 h 7 min [arc:45ad862f4fce6b57].
- 15:05, 59 min [arc:4ed630d33f1480f1].
Sleep cycles: 00:33 [arc:3a53de69df46dfec]; 19:01 [arc:5e58443ac55520ac].
Expectations resolved: 331 (of the 256 listed: 251 unscored, 4 confirmed, 1 claim_upheld=false). 8 still pending [day:2026-10-09].
Refused or made to wait: 52 gpu_wait, 14 visual_deferral [day:2026-10-09].
Conversation threads: open-loop-5cb6cd032923, 4 returns, day_boundary [arc:1e63167741582226]; open-loop-639498bb10c0, 0 returns, day_boundary [arc:5afab5a718d5b81c].
Instrument warnings: broadcast log gaps today: 2 (recorder outage or restart) [day:2026-10-09] | curiosity arc a6e49188fd4f7fa1 (ca97ade74c1d): process longer than 4 h: its start column may predate a stall or retry [arc:a6e49188fd4f7fa1]."""


def test_closed_day_renders_exactly_and_under_cap():
    block = render_closed_day_block(day_1009())
    assert block.text == BLOCK_1009
    assert len(block.text) <= DAY_BLOCK_MAX_CHARS and block.lines_dropped == 0


def test_first_line_says_frozen_at_close():
    first = render_closed_day_block(day_1009()).text.splitlines()[0]
    assert "as recorded at close" in first and "rows that arrived later are not in it" in first


def test_every_ref_resolves_to_a_record_from_the_day():
    day = day_1009()
    block = render_closed_day_block(day)
    refs = re.findall(r"\[((?:arc|day):[^\]]+)\]", block.text)
    assert refs and set(refs) == set(block.records)
    stored = {a.arc_id for a in day.arcs}
    for ref in refs:
        if ref.startswith("arc:"):
            assert ref[4:] in stored
            assert block.records[ref]["arc_id"] == ref[4:]
    assert block.records["day:2026-10-09"]["arcs_total"] == 291


def test_every_line_cites_something():
    for line in render_closed_day_block(day_1009()).text.splitlines():
        if line.endswith(":"):  # a list heading; its items cite
            continue
        assert re.search(r"\[(arc|day):", line), line


def test_labels_are_rendered_text_only():
    block = render_closed_day_block(day_1009())
    assert block.labels["Harness closure prediction error"] == ["2ce0b486a356bbd2"]
    assert block.labels["15:00"] == ["2545de72655edb66"]
    assert all(label in block.text for label in block.labels)


def test_missing_day_renders_nothing():
    assert render_closed_day_block(None) is None


def test_cap_drops_lowest_priority_lines_and_says_so():
    block = render_closed_day_block(day_1009(), max_chars=900)
    assert len(block.text) <= 900 and block.lines_dropped > 0
    assert block.text.startswith("Closed day 2026-10-09")
    assert "left out to fit) [day:2026-10-09]" in block.text.splitlines()[-1]
    assert set(re.findall(r"\[((?:arc|day):[^\]]+)\]", block.text)) == set(block.records)


def test_empty_closed_day_is_a_real_record_not_a_placeholder():
    day = day_1009().model_copy(update={"arcs": []})
    day = day.model_copy(update={"frame": day.frame.model_copy(update={
        "expectations_resolved_today": [], "expectations_resolved_total": 0, "expectations_pending": [],
        "constraint_event_ids": [], "warnings": []})})
    text = render_closed_day_block(day).text
    assert text.splitlines()[1] == "No arcs were recorded on this day [day:2026-10-09]."


def test_attention_line_numbers_match_what_they_cite():
    """#2623 truth eval: a group total cites the day (whose record holds it), the cited arc's own
    dwell and returns cite the arc. A one-arc group states only that arc's numbers."""
    day = day_1009()
    block = render_closed_day_block(day)
    by_id = {a.arc_id: a for a in day.arcs}
    line = next(l for l in block.text.splitlines() if l.startswith("- Harness closure prediction error:"))
    assert by_id["2ce0b486a356bbd2"].attention_returns == 3 and "3 returns [arc:2ce0b486a356bbd2]" in line
    group = block.records["day:2026-10-09"]["attention_groups"][by_id["2ce0b486a356bbd2"].subject_ref]
    assert group["arcs"] == 11 and "over 11 arcs [day:2026-10-09]" in line
    assert len(block.records["day:2026-10-09"]["attention_groups"]) == 5

    one = day.model_copy(update={"arcs": [by_id["2ce0b486a356bbd2"]]})
    solo = render_closed_day_block(one).text.splitlines()
    assert "- Harness closure prediction error: 39 min, 3 returns [arc:2ce0b486a356bbd2]." in solo


def test_attention_groups_follow_the_lines_that_survive_the_cap():
    day = day_1009()
    block = render_closed_day_block(day, max_chars=1000)
    groups = block.records["day:2026-10-09"]["attention_groups"]
    assert groups, block.text
    for subject_ref in groups:
        label = next(a.subject_label for a in day.arcs if a.subject_ref == subject_ref and a.kind == "attention")
        assert any(l.startswith(f"- {label}:") for l in block.text.splitlines())
    assert len(groups) < 5


def test_same_label_groups_keep_only_the_one_whose_line_survives():
    day = day_1009()
    by_id = {a.arc_id: a for a in day.arcs}
    harness_ref = by_id["2ce0b486a356bbd2"].subject_ref
    route_ref = by_id["f6ddd30f4a7edd2b"].subject_ref
    # Give the Route group the Harness label: same text, different subject.
    arcs = [a.model_copy(update={"subject_label": by_id["2ce0b486a356bbd2"].subject_label})
            if a.subject_ref == route_ref else a for a in day.arcs]
    full = render_closed_day_block(day.model_copy(update={"arcs": arcs}))
    assert {harness_ref, route_ref} <= set(full.records["day:2026-10-09"]["attention_groups"])
    capped = render_closed_day_block(day.model_copy(update={"arcs": arcs}), max_chars=1000)
    kept = capped.records["day:2026-10-09"]["attention_groups"]
    assert harness_ref in kept and route_ref not in kept


# --- R4 immune findings ------------------------------------------------------------------------

def _finding(node="node:substrate.route", channel="prediction_error", kind="decayed_to_zero",
             start="2026-10-09T09:10:00+00:00", end="2026-10-09T15:40:00+00:00"):
    return {"metric_id": f"{node}.{channel}", "node": node, "channel": channel, "kind": kind,
            "window_start": start, "window_end": end, "evidence": {"ratio": 0.92}}


def test_no_immune_findings_renders_nothing_new():
    assert render_closed_day_block(day_1009(), immune_findings=[]).text == BLOCK_1009
    assert render_closed_day_block(day_1009(), immune_findings=None).text == BLOCK_1009
    assert "gauge" not in BLOCK_1009


def test_immune_finding_renders_one_plain_cited_sentence_in_local_time():
    block = render_closed_day_block(day_1009(), immune_findings=[_finding()])
    lines = [ln for ln in block.text.splitlines() if "gauge" in ln]
    # 09:10Z..15:40Z is 03:10..09:40 in America/Denver (MDT).
    assert lines == ["My route prediction error gauge looked stuck (decayed to zero) from 03:10 to 09:40 "
                     "[day:2026-10-09]."]
    rec = block.records["day:2026-10-09"]["immune_findings"]
    assert rec == [{"metric_id": "node:substrate.route.prediction_error", "kind": "decayed_to_zero",
                    "window_start": "2026-10-09T09:10:00+00:00", "window_end": "2026-10-09T15:40:00+00:00"}]


def test_immune_findings_cap_at_five_then_and_n_more():
    many = [_finding(node=f"node:substrate.n{i}", kind="constant",
                     start=f"2026-10-09T0{i}:00:00+00:00") for i in range(8)]
    block = render_closed_day_block(day_1009(), immune_findings=many)
    text = block.text
    assert len(text) <= DAY_BLOCK_MAX_CHARS and block.lines_dropped > 0   # lower-priority lines yield first
    assert sum("gauge looked stuck (constant)" in ln for ln in text.splitlines()) == 5
    assert "And 3 more stuck gauges [day:2026-10-09]." in text


def test_malformed_immune_rows_are_dropped_not_invented():
    junk = [None, "x", {"kind": "constant"}, _finding(kind="made_up"), _finding(start="not a date"),
            _finding(start="2026-10-09T09:10:00")]  # naive timestamp
    assert render_closed_day_block(day_1009(), immune_findings=junk).text == BLOCK_1009


def test_stuck_gauges_never_evict_attention_or_conversation():
    many = [_finding(node=f"node:substrate.n{i}", kind="constant",
                     start=f"2026-10-09T0{i}:00:00+00:00") for i in range(8)]
    block = render_closed_day_block(day_1009(), immune_findings=many, max_chars=1400)
    assert "Talked with Juniper" in block.text and "Attention, most time first:" in block.text
    shown = sum("gauge looked stuck" in ln for ln in block.text.splitlines())
    assert len(block.records["day:2026-10-09"]["immune_findings"]) == shown


def test_company_seen_by_two_cameras_is_not_counted_as_two_visits():
    """Issue #5770: one sit-down, two cameras. One camera alone keeps the plain count."""
    def header(*streams):
        day = day_1009()
        some = [a.model_copy(update={"kind": "company", "subject_ref": s, "arc_id": f"c{i}"})
                for i, s in enumerate(streams) for a in day.arcs[:1]]
        return render_closed_day_block(day.model_copy(update={"arcs": some})).text.splitlines()[0]

    assert "2 company (counted per camera)" in header("cam0", "carbon")
    assert "2 company [day" in header("cam0", "cam0")


def test_heavy_binding_strain_threads_and_faculties_cap_and_preserve_day_sections():
    """Regression for live 2026-12-24..28 cliff: uncapped binding/strain lines (>1200 chars) used to
    evict Sleep, Expectations, Refusals, Threads, Play, Track record, and Pursuits, then drop
    themselves leaving >1000 empty chars."""
    from datetime import timedelta
    from orion.schemas.temporal_self import ArcBindingV1, TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    extra: list[TemporalSelfArcV1] = []
    # 9 strain arcs (1 still strained at midnight, plus 8 shorter spells)
    for i in range(9):
        b = t0 + timedelta(minutes=i * 30)
        dur = 90 if i == 4 else 15
        extra.append(TemporalSelfArcV1(
            arc_id=f"st{i:014x}", day_id=base.day_id, kind="strain",
            subject_ref="arousal:strained", subject_label="gpu_queue_sustained",
            status="closed", closed_reason="day_boundary" if i == 8 else "process_ended",
            began_at=b, episode_began_at=b, ended_at=b + timedelta(minutes=dur),
            last_seen_at=b + timedelta(minutes=dur),
        ))
    # 18 binding arcs across 4 constraints (repeated lane:agent + midnight-open energy & chat)
    constraints = ["lane:agent"] * 12 + ["lane:agent-gpu2"] * 4 + ["energy", "lane:chat"]
    for i, c in enumerate(constraints):
        b = t0 + timedelta(minutes=i * 20)
        dur = 120 if c == "energy" else (60 if c == "lane:chat" else 20 + i)
        extra.append(TemporalSelfArcV1(
            arc_id=f"bd{i:014x}", day_id=base.day_id, kind="binding",
            subject_ref=f"binding:{c}", subject_label=c,
            status="closed", closed_reason="day_boundary" if c in ("energy", "lane:chat") else "process_ended",
            began_at=b, episode_began_at=b, ended_at=b + timedelta(minutes=dur),
            last_seen_at=b + timedelta(minutes=dur),
            binding=ArcBindingV1(
                constraint=c, bind_state="binding", price=0.8, level=1.0, line=1.0, unit="jobs",
            ),
        ))
    # 6 additional concern threads (8 total with day_1009's 2)
    for i in range(6):
        b = t0 + timedelta(minutes=10 + i * 15)
        extra.append(TemporalSelfArcV1(
            arc_id=f"th{i:014x}", day_id=base.day_id, kind="concern",
            subject_ref=f"open-loop-{i:012x}", subject_label=f"topic {i}",
            status="closed", closed_reason="day_boundary" if i == 5 else "verdict",
            began_at=b, ended_at=b + timedelta(minutes=10), last_seen_at=b + timedelta(minutes=10),
            attention_returns=i,
        ))
    # 8 faculty arcs
    for i in range(8):
        b = t0 + timedelta(minutes=5 + i * 10)
        extra.append(TemporalSelfArcV1(
            arc_id=f"fa{i:014x}", day_id=base.day_id, kind="faculty",
            subject_ref=f"faculty:act.durable.sample_{i}.run",
            subject_label=f"act.durable.sample_{i}.run miscalibrated",
            status="closed", closed_reason="day_boundary",
            began_at=b, episode_began_at=b, ended_at=b + timedelta(hours=1),
            last_seen_at=b + timedelta(hours=1),
        ))
    # 2 pursuit arcs
    for i in range(2):
        b = t0 + timedelta(hours=2 + i)
        extra.append(TemporalSelfArcV1(
            arc_id=f"pu{i:014x}", day_id=base.day_id, kind="pursuit",
            subject_ref=f"pursuit:p{i}", subject_label=f"verify chronology layout {i}",
            status="closed", closed_reason="day_boundary",
            began_at=b, ended_at=b + timedelta(minutes=30), last_seen_at=b + timedelta(minutes=30),
        ))

    heavy = base.model_copy(update={"arcs": list(base.arcs) + extra})
    block = render_closed_day_block(heavy)
    assert len(block.text) <= DAY_BLOCK_MAX_CHARS
    assert len(block.text) > 1900, f"unexpected empty cliff: {len(block.text)}/2400\n{block.text}"
    lines = block.text.splitlines()
    for heading in ("Strained:", "Body limits binding:", "Sleep cycles:", "Expectations resolved:",
                    "Refused or made to wait:", "Conversation threads:", "Track record:", "Pursuits (2):"):
        assert any(ln.startswith(heading) for ln in lines), f"missing {heading}\n{block.text}"
    strain_ln = next(ln for ln in lines if ln.startswith("Strained:"))
    binding_ln = next(ln for ln in lines if ln.startswith("Body limits binding:"))
    thread_ln = next(ln for ln in lines if ln.startswith("Conversation threads:"))
    faculty_ln = next(ln for ln in lines if ln.startswith("Track record:"))
    assert "; and 7 more [day:2026-10-09]." in strain_ln and "still strained at midnight" in strain_ln
    assert "; and 16 more [day:2026-10-09]." in binding_ln
    assert "electricity allowance" in binding_ln and "chat GPU lane full" in binding_ln
    assert "; and 6 more [day:2026-10-09]." in thread_ln
    assert "; and 6 more [day:2026-10-09]." in faculty_ln
    # Every ref resolves and no orphaned list heading ("...:") remains without a bullet under it.
    assert set(re.findall(r"\[((?:arc|day):[^\]]+)\]", block.text)) == set(block.records)
    for i, ln in enumerate(lines):
        if ln.endswith(":") and not ln.startswith("- "):
            assert i + 1 < len(lines) and lines[i + 1].startswith("- "), f"orphan heading: {ln}"


def test_binding_cap_keeps_two_spells_when_only_one_constraint_binds():
    from datetime import timedelta
    from orion.schemas.temporal_self import ArcBindingV1, TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    arcs = [
        TemporalSelfArcV1(
            arc_id=f"ba{i:014x}", day_id=base.day_id, kind="binding",
            subject_ref="binding:lane:agent", subject_label="lane:agent",
            status="closed", closed_reason="process_ended",
            began_at=t0 + timedelta(minutes=i * 30), episode_began_at=t0 + timedelta(minutes=i * 30),
            ended_at=t0 + timedelta(minutes=i * 30 + (10 + i * 5)),
            last_seen_at=t0 + timedelta(minutes=i * 30 + (10 + i * 5)),
            binding=ArcBindingV1(
                constraint="lane:agent", bind_state="binding", price=0.5, level=1.0, line=1.0, unit="jobs",
            ),
        )
        for i in range(5)
    ]
    block = render_closed_day_block(base.model_copy(update={"arcs": arcs}))
    binding_ln = next(ln for ln in block.text.splitlines() if ln.startswith("Body limits binding:"))
    assert binding_ln.count("[arc:") == 2 and "; and 3 more [day:2026-10-09]." in binding_ln


def test_priority_first_packing_keeps_smaller_same_priority_line_and_drops_orphan_heading():
    from datetime import timedelta
    from orion.schemas.temporal_self import TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    # Give Track record two long faculty names, plus a compact Pursuits line at the same priority 3.
    facs = [
        TemporalSelfArcV1(
            arc_id=f"fl{i:014x}", day_id=base.day_id, kind="faculty",
            subject_ref=f"faculty:act.durable.very_long_faculty_name_for_packing_test_{i}.execute",
            subject_label=f"act.durable.very_long_faculty_name_for_packing_test_{i}.execute miscalibrated",
            status="closed", closed_reason="day_boundary",
            began_at=t0 + timedelta(minutes=i), episode_began_at=t0 + timedelta(minutes=i),
            ended_at=t0 + timedelta(hours=1), last_seen_at=t0 + timedelta(hours=1),
        )
        for i in range(2)
    ]
    pursuit = TemporalSelfArcV1(
        arc_id="pu00000000000099", day_id=base.day_id, kind="pursuit",
        subject_ref="pursuit:p99", subject_label="short pursuit",
        status="closed", closed_reason="day_boundary",
        began_at=t0 + timedelta(hours=1), ended_at=t0 + timedelta(hours=2), last_seen_at=t0 + timedelta(hours=2),
    )
    # Strip attention/conversation/warnings so only header, Curiosity runs, Sleep, Expectations,
    # Refusals, Track record (~250 chars), and Pursuits (~60 chars) compete under a tight cap.
    small_arcs = [a for a in base.arcs if a.kind in ("curiosity", "sleep")] + facs + [pursuit]
    day = base.model_copy(update={
        "arcs": small_arcs,
        "frame": base.frame.model_copy(update={"warnings": []}),
    })
    full = render_closed_day_block(day)
    # Pick a cap where Track record won't fit after Sleep/Expectations/Refusals, but Pursuits DOES fit.
    track_ln = next(ln for ln in full.text.splitlines() if ln.startswith("Track record:"))
    pursuit_ln = next(ln for ln in full.text.splitlines() if ln.startswith("Pursuits (1):"))
    # Baseline size up through Refusals + footer + Pursuits, strictly less than adding Track record.
    kept_before_track = [ln for ln in full.text.splitlines()
                         if ln.startswith(("Closed day", "Sleep cycles:", "Expectations resolved:", "Refused"))]
    tight_cap = len("\n".join(kept_before_track)) + len(pursuit_ln) + 75
    assert tight_cap < len("\n".join(kept_before_track)) + len(track_ln) + 60
    tight = render_closed_day_block(day, max_chars=tight_cap)
    assert "Pursuits (1):" in tight.text and "Track record:" not in tight.text
    assert "Curiosity runs" not in tight.text or any(ln.startswith("- ") for ln in tight.text.splitlines())


def test_curiosity_more_bullet_never_renders_orphan_or_skips_earlier_runs():
    """Review Finding 1 & 2: when >10 curiosity runs exist under a tight cap, '- and N more' must
    never appear without all 10 bullets above it, and bullet #1 must never jump ahead of bullet #0."""
    from datetime import timedelta
    from orion.schemas.temporal_self import TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    # First curiosity run carries a long warning; 13 shorter runs follow (14 total).
    runs = [
        TemporalSelfArcV1(
            arc_id="cu00000000000000", day_id=base.day_id, kind="curiosity",
            subject_ref="curiosity:0", subject_label="long warned run",
            status="closed", closed_reason="process_ended",
            began_at=t0, ended_at=t0 + timedelta(hours=5), last_seen_at=t0 + timedelta(hours=5),
            warnings=["process longer than 4 h: its start column may predate a stall or retry"],
        ),
        *(
            TemporalSelfArcV1(
                arc_id=f"cu{i:014x}", day_id=base.day_id, kind="curiosity",
                subject_ref=f"curiosity:{i}", subject_label=f"run {i}",
                status="closed", closed_reason="process_ended",
                began_at=t0 + timedelta(minutes=i * 10),
                ended_at=t0 + timedelta(minutes=i * 10 + 12),
                last_seen_at=t0 + timedelta(minutes=i * 10 + 12),
            )
            for i in range(1, 14)
        ),
    ]
    day = base.model_copy(update={
        "arcs": runs,
        "frame": base.frame.model_copy(update={
            "expectations_resolved_today": [], "expectations_resolved_total": 0, "expectations_pending": [],
            "constraint_event_ids": [], "warnings": [],
        }),
    })
    header_len = len(render_closed_day_block(day).text.splitlines()[0])
    # Sweep tight caps around header + heading + 1..4 bullets: never orphan "- and 4 more" or skip #0.
    for extra in (40, 80, 120, 180, 260, 400):
        blk = render_closed_day_block(day, max_chars=header_len + extra)
        lines = blk.text.splitlines()
        assert not any(ln.startswith("- and ") for ln in lines), blk.text
        if any(ln.startswith("Curiosity runs") for ln in lines):
            assert "[arc:cu00000000000000]" in blk.text, f"bullet #0 skipped under cap={header_len + extra}:\n{blk.text}"


def test_attention_heading_packs_atomically_and_preserves_rank_order():
    """Review Findings 2 & 3: 'Attention, most time first:' never appears without its #1 bullet,
    and a shorter lower-ranked attention bullet never jumps over an unkept higher-ranked bullet."""
    base = day_1009()
    # At max_chars=1055, priority-3 summary lines cannot all fit so priority-4/5 curiosity must not jump in.
    blk = render_closed_day_block(base, max_chars=1055)
    assert "Curiosity runs" not in blk.text
    # Even under extreme caps (< header + attention heading + #1), no orphan Attention heading.
    for cap in (200, 320, 420, 520, 700, 900):
        b = render_closed_day_block(base, max_chars=cap)
        lines = b.text.splitlines()
        for i, ln in enumerate(lines):
            if ln.endswith(":") and not ln.startswith("- "):
                assert i + 1 < len(lines) and lines[i + 1].startswith("- "), f"orphan at cap={cap}:\n{b.text}"


def test_track_record_prioritizes_midnight_broken_faculty_over_earlier_miscalibrated():
    """Review Finding 4: when >2 faculties exist, a still-broken midnight faculty beats two brief
    earlier miscalibrated spells."""
    from datetime import timedelta
    from orion.schemas.temporal_self import TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    facs = [
        TemporalSelfArcV1(
            arc_id="fm00000000000001", day_id=base.day_id, kind="faculty",
            subject_ref="faculty:act.hub.early_one.look", subject_label="act.hub.early_one.look miscalibrated",
            status="closed", closed_reason="process_ended",
            began_at=t0, episode_began_at=t0, ended_at=t0 + timedelta(minutes=15),
            last_seen_at=t0 + timedelta(minutes=15),
        ),
        TemporalSelfArcV1(
            arc_id="fm00000000000002", day_id=base.day_id, kind="faculty",
            subject_ref="faculty:act.hub.early_two.look", subject_label="act.hub.early_two.look miscalibrated",
            status="closed", closed_reason="process_ended",
            began_at=t0 + timedelta(minutes=20), episode_began_at=t0 + timedelta(minutes=20),
            ended_at=t0 + timedelta(minutes=35), last_seen_at=t0 + timedelta(minutes=35),
        ),
        TemporalSelfArcV1(
            arc_id="fb00000000000003", day_id=base.day_id, kind="faculty",
            subject_ref="faculty:act.hub.camera_sight.look", subject_label="act.hub.camera_sight.look broken",
            status="closed", closed_reason="day_boundary",
            began_at=t0 + timedelta(hours=5), episode_began_at=t0 + timedelta(hours=5),
            ended_at=t0 + timedelta(hours=6), last_seen_at=t0 + timedelta(hours=6),
        ),
    ]
    blk = render_closed_day_block(base.model_copy(update={"arcs": facs}))
    track_ln = next(ln for ln in blk.text.splitlines() if ln.startswith("Track record:"))
    assert "[arc:fb00000000000003]" in track_ln and "still so at midnight" in track_ln
    assert "; and 1 more [day:2026-10-09]." in track_ln


def test_threads_cap_keeps_orphans_and_source_stale_binding_renders_cleanly():
    """Review Finding 5: Conversation threads keeps frame orphans alongside capped threads, and
    source_stale binding arcs still render their 'last read binding at' wording."""
    from datetime import timedelta
    from orion.schemas.temporal_self import ArcBindingV1, OpenThreadV1, TemporalSelfArcV1

    base = day_1009()
    t0 = base.arcs[0].began_at
    threads = [
        TemporalSelfArcV1(
            arc_id=f"tc{i:014x}", day_id=base.day_id, kind="concern",
            subject_ref=f"open-loop-{i:012x}", subject_label=f"thread {i}",
            status="closed", closed_reason="day_boundary" if i == 3 else "verdict",
            began_at=t0 + timedelta(minutes=i * 10), ended_at=t0 + timedelta(minutes=i * 10 + 5),
            last_seen_at=t0 + timedelta(minutes=i * 10 + 5), attention_returns=i,
        )
        for i in range(4)
    ]
    stale_binding = TemporalSelfArcV1(
        arc_id="bs00000000000001", day_id=base.day_id, kind="binding",
        subject_ref="binding:lane:chat", subject_label="lane:chat",
        status="closed", closed_reason="source_stale",
        began_at=t0, episode_began_at=t0, ended_at=t0 + timedelta(minutes=30),
        last_seen_at=t0 + timedelta(minutes=30),
        binding=ArcBindingV1(
            constraint="lane:chat", bind_state="binding", price=0.7, level=1.0, line=1.0, unit="jobs",
        ),
    )
    orphan = OpenThreadV1(
        subject_ref="open-loop-orphan", subject_label="missing loop",
        arc_id="deadbeef00000001", first_seen_today=t0, last_returned=t0,
    )
    day = base.model_copy(update={
        "arcs": threads + [stale_binding],
        "frame": base.frame.model_copy(update={"open_threads": [orphan]}),
    })
    blk = render_closed_day_block(day)
    thread_ln = next(ln for ln in blk.text.splitlines() if ln.startswith("Conversation threads:"))
    binding_ln = next(ln for ln in blk.text.splitlines() if ln.startswith("Body limits binding:"))
    assert "missing loop, open at close, arc deadbeef00000001 not in the day record [day:2026-10-09]" in thread_ln
    assert "; and 2 more [day:2026-10-09]." in thread_ln
    assert "last read binding at" in binding_ln
