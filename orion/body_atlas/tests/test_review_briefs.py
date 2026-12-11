"""Review briefs: fence peel, organ checks, ledger idempotency.

Spec: docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md
"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import pytest

from orion.body_atlas import review_briefs as rb
from orion.body_atlas.field_notes import BodyMapEntryV1
from orion.session_threads import core

DENY = {hashlib.sha256(b"zorblax").hexdigest()}
HUB = "organ:aaaaaaaaaa"
FOREIGN = "organ:deadbeef"
HUB_FILE = "services/orion-hub/app/loop.py"
NEW_FILE = "services/something-new/app/main.py"
FILES = [HUB_FILE, NEW_FILE]
GOOD = (
    f"[pr_diff {HUB_FILE}] The hub peels the fence before it posts the comment. "
    "[review_answer] I read that file in the diff."
)


def _hub() -> BodyMapEntryV1:
    return BodyMapEntryV1(
        prefix="services/orion-hub/", files=1, part_id="part:orion-hub", part_live=True,
        organ_id=HUB, organ_name="hub",
    )


def _gap() -> BodyMapEntryV1:
    return BodyMapEntryV1(
        prefix="services/something-new/", files=1, part_id="part:something-new", part_live=False,
        atlas_gap=True,
    )


def _fence(**over) -> dict:
    base = {
        "impact": GOOD,
        "organs": [HUB],
        "unverifiable": False,
        "empty_shell_risk": False,
        "live_checks": [],
    }
    base.update(over)
    return base


def _brief(**over) -> rb.BodyChangeReviewBriefV1:
    args = dict(
        pr_number=12, thread_id="th-1", turn_id="turn-1", round_index=1,
        body_map=[_hub()], files=FILES, mapped_head_sha="abc123", denylist=DENY,
        fence=_fence(), no_questions=True, written_at="2026-12-06T00:00:00+00:00",
    )
    args.update(over)
    return rb.validate_and_build_brief(**args)


def test_peel_body_change_before_no_questions():
    text = (
        "NO QUESTIONS\n\n```body_change\nimpact: NONE\norgans: NONE\n"
        "unverifiable: no\nempty_shell_risk: no\nlive_checks: NONE\n```"
    )
    rest, fence = rb.peel_body_change_fence(text)
    assert core.is_no_questions(rest)
    assert fence is not None
    assert fence["impact"] is None
    assert fence["organs"] == []
    assert fence["live_checks"] == []
    assert fence["unverifiable"] is False and fence["empty_shell_risk"] is False


def test_other_fence_stays_in_the_remainder():
    text = "See\n\n```python\nprint(1)\n```\n\nNO QUESTIONS\n\n```body_change\nimpact: NONE\norgans: NONE\nunverifiable: no\nempty_shell_risk: no\nlive_checks: NONE\n```"
    rest, fence = rb.peel_body_change_fence(text)
    assert fence is not None and fence["impact"] is None
    assert "```python" in rest and "print(1)" in rest
    assert "body_change" not in rest


def test_unclosed_fence_is_missing():
    text = "NO QUESTIONS\n\n```body_change\nimpact: NONE\norgans: NONE\nunverifiable: no\n"
    rest, fence = rb.peel_body_change_fence(text)
    assert fence is None
    assert "```body_change" in rest


def test_a_bad_closed_fence_is_cut_and_counts_as_missing():
    text = "NO QUESTIONS\n\n```body_change\nimpact: NONE\n```"
    rest, fence = rb.peel_body_change_fence(text)
    assert fence is None
    assert core.is_no_questions(rest)


def test_two_body_change_fences_are_missing():
    block = "```body_change\nimpact: NONE\norgans: NONE\nunverifiable: no\nempty_shell_risk: no\nlive_checks: NONE\n```"
    text = f"NO QUESTIONS\n\n{block}\n{block}"
    rest, fence = rb.peel_body_change_fence(text)
    assert fence is None
    assert rest == text


def test_organ_mismatch_forces_null_impact(caplog):
    rec = _brief(fence=_fence(organs=[FOREIGN], impact=GOOD))
    assert rec.impact is None
    assert rec.claims == []
    assert rec.flags.fence_organs_rejected is True
    assert rec.flags.claims_refused is False
    assert FOREIGN in (rec.refusal_reason or "")
    assert "review_brief_fence_organs_rejected" in caplog.text


def test_narrow_atlas_gap_rejects_foreign_organ():
    # something-new is a gap with no organ. Hub's organ is HUB. FOREIGN belongs to neither.
    # The gap must not waive FOREIGN.
    rec = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(organs=[FOREIGN], impact=f"[pr_diff {HUB_FILE}] The hub file changed in this diff."),
    )
    assert rec.impact is None
    assert rec.flags.fence_organs_rejected is True
    assert rec.flags.atlas_gap is True
    kept = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(organs=[HUB], impact=f"[pr_diff {HUB_FILE}] The hub file changed in this diff."),
    )
    assert kept.flags.fence_organs_rejected is False
    assert kept.impact is not None
    assert [(c.label, c.refs) for c in kept.claims] == [("pr_diff", [HUB_FILE])]
    # The new service can be described by its path, with organs NONE. That is not a foreign organ.
    by_path = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(
            organs=[],
            impact=f"[pr_diff {NEW_FILE}] This adds a service the atlas does not know yet.",
        ),
    )
    assert by_path.flags.fence_organs_rejected is False
    assert by_path.impact is not None
    assert by_path.flags.atlas_gap is True
    # A made-up organ id is still rejected when the only cited file is the new service.
    # The gap covers that group. It does not accept an id the prompt never showed.
    invented = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(
            organs=[FOREIGN],
            impact=f"[pr_diff {NEW_FILE}] This adds a service the atlas does not know yet.",
        ),
    )
    assert invented.impact is None and invented.flags.fence_organs_rejected is True


def test_reflection_only_impact_is_a_code_record():
    rec = _brief(fence=_fence(organs=[], impact="[reflection] I may notice this change later on."))
    assert rec.impact is None and rec.claims == []
    assert rec.flags.claims_refused is True
    assert "reflection alone" in (rec.refusal_reason or "")


def test_pr_diff_ref_must_be_a_file_in_this_pr():
    rec = _brief(fence=_fence(
        organs=[HUB],
        impact="[pr_diff services/not-in-the-pr/app/x.py] The hub file changed in this diff.",
    ))
    assert rec.impact is None and rec.claims == []
    assert rec.flags.claims_refused is True
    assert "pr_diff refs must be files" in (rec.refusal_reason or "")


def test_the_word_and_between_paths_is_a_separator():
    """Hub's old example wrote ``and`` between paths. Orion copied it on live reviews (#4635)."""
    rec = _brief(fence=_fence(
        organs=[HUB],
        impact=f"[pr_diff {HUB_FILE} and {NEW_FILE} & {HUB_FILE}] The hub file changed in this diff.",
    ))
    assert rec.flags.claims_refused is False and rec.refusal_reason is None
    assert rec.claims[0].refs == [HUB_FILE, NEW_FILE, HUB_FILE]
    assert rec.impact and rec.impact.startswith("[pr_diff]")
    assert rec.refused_impact is None


def test_a_refused_impact_keeps_its_words_as_refused():
    """A label miss drops the impact. The words stay readable, marked as refused (#4635)."""
    words = "Nothing I perceive changes; the merge adds one metric with no producer."
    rec = _brief(fence=_fence(organs=[HUB], impact=words))
    assert rec.impact is None and rec.claims == []
    assert rec.flags.claims_refused is True
    assert "label" in (rec.refusal_reason or "")
    assert rec.refused_impact == words
    lines = rb.earlier_review_lines(rb.earlier_review_section([rec], 12))
    text = "\n".join(lines)
    assert "impact: a refused claim (reason:" in text
    assert "refused words, not checked: Nothing I perceive" in text


def test_a_long_refused_impact_is_capped():
    rec = _brief(fence=_fence(organs=[HUB], impact="x " * 2000))
    assert rec.refused_impact is not None
    assert len(rec.refused_impact) <= rb.REFUSED_IMPACT_MAX


def test_an_old_ledger_row_without_refused_words_still_loads(tmp_path):
    row = _brief().model_dump()
    row.pop("refused_impact")
    path = tmp_path / "pr_review_briefs.jsonl"
    import json
    path.write_text(json.dumps(row) + "\n")
    records, skipped = rb.load(path)
    assert skipped == 0 and records[0].refused_impact is None


def test_the_letter_floor_matches_the_ledger_floor():
    """The letter keeps its own copy of the cutoff. Importing the letter module pulls in
    packages this job does not install, so the check reads the assignment as text."""
    root = Path(rb.__file__).resolve().parents[2]
    text = (root / "orion/orion_day/gather.py").read_text(encoding="utf-8")
    assert f'REVIEW_LETTER_NOT_BEFORE = "{rb.REVIEWS_BEGAN_AT}"' in text


def test_only_the_packet_prints_read_refused_words():
    """Refused words are never an impact. Letter, sky and temporal readers must read ``impact``."""
    import subprocess
    root = Path(rb.__file__).resolve().parents[2]
    hits = subprocess.run(
        ["git", "-C", str(root), "grep", "-l", "refused_impact", "--", "*.py"],
        capture_output=True, text=True,
    ).stdout.split()
    allowed = {
        "orion/body_atlas/review_briefs.py",
        "orion/body_atlas/tests/test_review_briefs.py",
        "orion/dig/__main__.py",
    }
    assert set(hits) <= allowed, sorted(set(hits) - allowed)


def test_the_fence_note_names_the_impact_labels():
    """Most live refusals were prose with no label. The impact line must ask for labels."""
    from orion.session_threads.body_change_fence import body_change_fence_note
    note = body_change_fence_note(["organ:aaaaaaaaaa"])
    impact_line = next(l for l in note.splitlines() if l.startswith("impact:"))
    for tag in ("[pr_diff", "[review_answer]", "[reflection]"):
        assert tag in impact_line


def test_hub_organ_does_not_cover_only_the_new_service_path():
    rec = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(
            organs=[HUB],
            impact=f"[pr_diff {NEW_FILE}] This adds a service the atlas does not know yet.",
        ),
    )
    assert rec.impact is None and rec.flags.fence_organs_rejected is True
    assert HUB in (rec.refusal_reason or "")
    kept = _brief(
        body_map=[_gap(), _hub()],
        fence=_fence(
            organs=[HUB],
            impact=f"[pr_diff {HUB_FILE}] The hub file changed in this diff.",
        ),
    )
    assert kept.flags.fence_organs_rejected is False and kept.impact is not None


def test_organ_reject_keeps_the_impact_parse_error(caplog):
    rec = _brief(fence=_fence(organs=[FOREIGN], impact="not a tagged sentence"))
    assert rec.impact is None
    assert rec.flags.fence_organs_rejected is True
    assert rec.flags.claims_refused is True
    assert "fence organs rejected" in (rec.refusal_reason or "")
    assert "every impact sentence" in (rec.refusal_reason or "")
    assert "review_brief_claims_refused" in caplog.text


def test_unreadable_denylist_fails_closed():
    with pytest.raises(rb.ReviewBriefError, match="could not be read"):
        _brief(denylist=None, fence=_fence(impact=None, organs=[]))


def test_personal_term_is_refused():
    with pytest.raises(rb.ReviewBriefError, match="personal term"):
        _brief(fence=_fence(
            organs=[HUB],
            impact=f"[pr_diff {HUB_FILE}] Zorblax moved the hub loop in this diff.",
        ))


def test_the_juniper_sentence_is_not_on_the_real_denylist():
    """A public sentence checked against the real hash file.

    A refusing word cannot be a fixture. The CI gate scans every tracked file,
    so writing one would publish it and fail the gate. This sentence is the
    shape that has to survive. ``zorblax`` above is the stand-in for a hit.
    """
    from orion.dig.body_map import privacy_denylist
    from orion.privacy.personal_terms import line_hits

    hashes = privacy_denylist(Path(__file__).resolve().parents[3])
    assert hashes
    sentence = f"[pr_diff {HUB_FILE}] This is how I show Juniper the hub route changed."
    assert line_hits(sentence, hashes) == set()


def test_double_append_same_turn_id_one_live(tmp_path):
    path = rb.ledger_path(tmp_path)
    first = _brief()
    other = _brief(fence=_fence(
        impact=f"[pr_diff {HUB_FILE}] A second wording of the same hub change.",
    ))
    assert other.turn_id == first.turn_id
    assert rb.append(path, first).brief_id == first.brief_id
    returned = rb.append(path, other)
    assert returned.brief_id == first.brief_id
    assert returned.impact == first.impact
    records, skipped = rb.load(path)
    assert skipped == 0 and len(records) == 1
    assert list(rb.live(records)) == [first.turn_id]
    # A different turn on the same PR is a second live brief.
    second = _brief(turn_id="turn-2", round_index=2)
    rb.append(path, second)
    live = rb.live(rb.load(path)[0])
    assert set(live) == {"turn-1", "turn-2"}
    assert live["turn-2"].pr_number == first.pr_number


def test_append_inside_ledger_lock_uses_its_own_lock_file(tmp_path):
    path = rb.ledger_path(tmp_path)
    with rb.ledger_lock(path):
        rb.append(path, _brief())
    assert (tmp_path / ".pr_review_briefs.lock").exists()
    assert not (tmp_path / ".pr_field_notes.lock").exists()
    assert len(rb.load(path)[0]) == 1


def test_a_bad_ledger_line_is_skipped_not_fatal(tmp_path):
    path = rb.ledger_path(tmp_path)
    rb.append(path, _brief())
    with path.open("a", encoding="utf-8") as fh:
        fh.write("{not json\n")
    records, skipped = rb.load(path)
    assert len(records) == 1 and skipped == 1


def test_brief_id_is_sha1_of_the_turn():
    digest = hashlib.sha1(b"turn-1").hexdigest()[:10]
    assert rb.brief_id_for(12, "turn-1") == f"rb:12:{digest}"
    assert _brief().brief_id == f"rb:12:{digest}"


def test_flags_for_paths_docs_and_design():
    design = rb.flags_for_paths(["docs/superpowers/specs/x.md"])
    assert design.docs_only and design.design_only
    docs = rb.flags_for_paths(["docs/readme.md"])
    assert docs.docs_only and not docs.design_only
    code = rb.flags_for_paths([HUB_FILE])
    assert not code.docs_only and not code.design_only
    mixed = rb.flags_for_paths(["docs/superpowers/specs/x.md", HUB_FILE])
    assert not mixed.docs_only and not mixed.design_only


def test_docs_only_brief_is_a_code_record_when_impact_is_none():
    paths = ["docs/superpowers/specs/x.md"]
    rec = _brief(body_map=[], files=paths, fence=None, no_questions=True)
    assert rec.impact is None
    assert rec.flags.docs_only and rec.flags.design_only
    assert rec.flags.no_body_impact and rec.flags.no_questions
    assert not rec.flags.tooling_only


def test_tooling_paths_with_no_body_map_set_tooling_only():
    rec = _brief(body_map=[], files=["scripts/check.py"], fence=None)
    assert rec.flags.tooling_only and rec.flags.no_body_impact
    assert not rec.flags.docs_only
    assert rec.flags.atlas_unavailable is False


def test_atlas_unavailable_is_not_a_calm_tooling_only():
    rec = _brief(body_map=[], files=["scripts/check.py"], fence=None, atlas_unavailable=True)
    assert rec.flags.atlas_unavailable is True
    assert rec.flags.tooling_only is False
    assert rec.flags.no_body_impact is False


def test_reviews_began_at_is_the_patch1_cutoff():
    began = datetime.fromisoformat(rb.REVIEWS_BEGAN_AT)
    assert began.isoformat() == "2026-12-06T00:00:00+00:00"
    assert _brief().schema_version == "body_change_review_brief.v1"
    assert not hasattr(_brief(), "supersedes")


def test_no_supersedes_field():
    assert "supersedes" not in rb.BodyChangeReviewBriefV1.model_fields


def test_the_packet_section_summarises_silence_and_keeps_a_long_impact_end():
    quiet = _brief(turn_id="quiet", fence=None, no_questions=False, written_at="2026-12-06T01:00:00+00:00")
    caveat = "the caveat sits at the end of the impact"
    long_impact = (
        "[pr_diff services/orion-hub/app/loop.py] I doubted the hub would see this. "
        + ("word " * 40)
        + f"[review_answer] {caveat}."
    )
    loud = _brief(
        turn_id="loud", fence=_fence(impact=long_impact, unverifiable=True,
                                     live_checks=["check one", "x" * 200, "check three", "check four"]),
        written_at="2026-12-06T02:00:00+00:00",
    )
    extra = [
        _brief(turn_id=f"more-{i}", fence=_fence(unverifiable=True), written_at=f"2026-12-06T0{i+3}:00:00+00:00")
        for i in range(3)
    ]
    section = rb.earlier_review_section([loud, quiet, *extra], 12)
    section["ledger_path"] = "/mnt/orion-fcc/self/pr_review_briefs.jsonl"
    section["ledger_exists"] = True
    text = "\n".join(rb.earlier_review_lines(section))
    assert "ledger: /mnt/orion-fcc/self/pr_review_briefs.jsonl" in text
    assert f"1 earlier brief, no impact recorded: {quiet.brief_id}" in text
    assert "round 1" in text and caveat in text and "I doubted the hub would see this." in text
    assert "x" * 200 not in text
    assert "(+1 more)" in text
    assert "1 more brief in the file" in text
    missing = rb.earlier_review_section([], 12)
    missing["ledger_path"] = "/mnt/orion-fcc/self/pr_review_briefs.jsonl"
    missing["ledger_exists"] = False
    missing_text = "\n".join(rb.earlier_review_lines(missing))
    assert "ledger missing:" in missing_text and "not a review that said nothing" in missing_text


def test_cited_brief_marks_tell_a_doubt_from_a_code_record():
    """Issue #4636: a field note that cites a brief shows what kind of review it was."""
    doubt = _brief(fence=_fence(unverifiable=True))
    plain = _brief(turn_id="turn-2")
    record = _brief(turn_id="turn-3", fence=_fence(impact="NONE"))
    assert doubt.impact and plain.impact and not record.impact
    marks = rb.cited_brief_marks([doubt.brief_id, "#7", plain.brief_id, record.brief_id, "rb:9:0000000000"],
                                 [doubt, plain, record])
    assert marks == [
        f"{doubt.brief_id}: an earlier doubt before the merge (unverifiable), not a settled fact",
        f"{plain.brief_id}: a review before the merge, no doubt flag",
        f"{record.brief_id}: no impact line written",
        "rb:9:0000000000: cited review brief is not in the ledger now",
    ]


def test_cited_marks_name_a_refused_claim_a_blank_fence_and_no_fence():
    """Issue #4884: three blank-impact briefs are not the same mark."""
    refused = _brief(
        turn_id="turn-refused",
        fence=_fence(impact="[pr_diff services/missing.py] not in the file list"),
    )
    blank = _brief(turn_id="turn-blank", fence=_fence(impact="NONE"))
    missing = _brief(turn_id="turn-missing", fence=None)
    assert refused.refusal_reason and refused.had_fence is True and not refused.impact
    assert blank.had_fence is True and not blank.impact and not blank.refusal_reason
    assert missing.had_fence is False and not missing.impact
    marks = rb.cited_brief_marks(
        [refused.brief_id, blank.brief_id, missing.brief_id], [refused, blank, missing])
    assert marks == [
        f"{refused.brief_id}: a refused claim (reason: {refused.refusal_reason})",
        f"{blank.brief_id}: no impact line written",
        f"{missing.brief_id}: no review fence",
    ]
