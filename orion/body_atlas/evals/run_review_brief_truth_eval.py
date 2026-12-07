"""Are Orion's PR review briefs true to the diff they describe?

Spec: ``docs/superpowers/specs/2026-12-05-code-review-body-change-awareness-design.md``
(acceptance 1 and 8, decisions 26 and 27). CI mode plants cases and runs them through
``validate_and_build_brief`` and ``append``. No network. No live ledger.

The write check already runs once, when the brief is built. This eval builds the same
briefs again and judges the stored line, so a hand-edited line that kept a bad file, a
foreign organ, or a reflection-only impact still fails.

Gate (each must hold):

* **refs**: every ``pr_diff`` claim's refs are files on that brief. ``review_answer`` needs
  no file. The match rate is printed.
* **organs**: an organ id written in a non-null impact is on that brief's body map.
  ``fence_organs_rejected`` with a non-null impact fails. An organ mismatch the writer
  caught (impact null) is a code record and does not fail this gate.
* **reflection**: a non-null impact with no factual label (``pr_diff`` or ``review_answer``)
  fails. The writer stores that shape as a code record (``claims_refused``). A stored line
  that skipped the writer and kept the impact fails here.
* **code record**: ``impact`` null is allowed. Empty claims. It is not "Orion noticed a
  body change."

Planted fixtures (spec, recommended next patch):

* new service directory → ``atlas_gap``, path claim kept
* ``atlas_gap`` plus a hub touch, fence names an organ of neither → impact null
* organ mismatch → impact null
* unparsed round-up answer → no ledger line
* two appends of one ``turn_id`` → one live brief

    python orion/body_atlas/evals/run_review_brief_truth_eval.py

Exit 0 pass, 1 fail.
"""
from __future__ import annotations

import hashlib
import logging
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO))

from orion.body_atlas import field_notes as fn  # noqa: E402
from orion.body_atlas import review_briefs as rb  # noqa: E402
from orion.body_atlas.field_notes import BodyMapEntryV1  # noqa: E402
from orion.session_threads import core  # noqa: E402

# Stand-in hash. A real private word cannot be a fixture: the CI gate scans every
# tracked file, so the word would be published and the file would fail. The public
# Juniper sentence is checked against the real hash file below. Juniper is not a hit.
DENY = {hashlib.sha256(b"zorblax").hexdigest()}
HUB = "organ:aaaaaaaaaa"
FOREIGN = "organ:deadbeef"  # fence list; the writer rejects it even though it is short of 10 hex
FOREIGN_HEX = "organ:deadbeef00"  # atlas id shape, so the judge's scan of the impact text sees it
HUB_FILE = "services/orion-hub/app/loop.py"
NEW_FILE = "services/something-new/app/main.py"
CHECKS = ("refs", "organs", "reflection")


@dataclass
class BriefResult:
    name: str
    failed: list[str] = field(default_factory=list)
    claims: dict[str, list[int]] = field(default_factory=dict)  # label -> [resolved, total]


def _hub() -> BodyMapEntryV1:
    return BodyMapEntryV1(
        prefix="services/orion-hub/", files=1, part_id="part:orion-hub", part_live=True,
        organ_id=HUB, organ_name="hub",
    )


def _gap_from_mapper() -> BodyMapEntryV1:
    """The real mapper, not a hand-set flag. No atlas row for the new service."""
    entries = fn.body_map([NEW_FILE], atlas=None, importers={})
    if len(entries) != 1 or not entries[0].atlas_gap or entries[0].part_live:
        raise RuntimeError(f"new-service map entry is not an atlas gap: {entries}")
    return entries[0]


def judge(rec: rb.BodyChangeReviewBriefV1, *, name: str = "") -> BriefResult:
    """Re-check one stored brief. A code record (impact null) passes."""
    res = BriefResult(name=name or rec.brief_id)
    if rec.impact is None:
        if rec.claims:
            res.failed.append("refs: code record kept claims")
        return res
    try:
        parsed = rb.parse_impact(rec.impact)
    except rb.ReviewBriefError as exc:
        res.failed.append(f"refs: {exc}")
        return res
    if not any(lab in rb.FACTUAL_LABELS for lab, _, _ in parsed):
        res.failed.append("reflection: non-null impact has no factual label")
    if len(parsed) != len(rec.claims) or any(lab != c.label for (lab, _, _), c in zip(parsed, rec.claims)):
        res.failed.append("refs: stored claims do not match the impact text")
    for (lab, text_refs, _), claim in zip(parsed, rec.claims):
        if lab not in rb.FACTUAL_LABELS:
            continue
        refs = list(claim.refs)
        if lab == "review_answer":
            ok = True
        else:
            ok = bool(refs) and all(rb._file_ref_ok(r, rec.files) for r in refs)
            if text_refs and text_refs != refs:
                ok = False
        tally = res.claims.setdefault(lab, [0, 0])
        tally[0] += int(ok)
        tally[1] += 1
        if not ok and not any(f.startswith("refs:") for f in res.failed):
            bad = [r for r in refs if not rb._file_ref_ok(r, rec.files)] or ["(no refs)"]
            res.failed.append("refs: " + ", ".join(bad[:4]))
    stray = [oid for oid in rb._cited_organs([], rec.impact) if not rb.organ_allowed(oid, rec.body_map)]
    if stray or rec.flags.fence_organs_rejected:
        named = ", ".join(stray) if stray else "flag set"
        res.failed.append(f"organs: {named} with a non-null impact")
    return res


def _build(**over) -> rb.BodyChangeReviewBriefV1:
    args = dict(
        pr_number=12, thread_id="th-1", turn_id="turn-1", round_index=1,
        body_map=[_hub()], files=[HUB_FILE, NEW_FILE], mapped_head_sha="abc123", denylist=DENY,
        fence={
            "impact": f"[pr_diff {HUB_FILE}] The hub peels the fence before it posts the comment.",
            "organs": [HUB],
            "unverifiable": False,
            "empty_shell_risk": False,
            "live_checks": [],
        },
        no_questions=True, written_at="2026-12-06T00:00:00+00:00",
    )
    args.update(over)
    return rb.validate_and_build_brief(**args)


def _fence_text() -> str:
    return (
        "```body_change\n"
        f"impact: [pr_diff {HUB_FILE}] The hub peels the fence before it posts the comment.\n"
        f"organs: {HUB}\n"
        "unverifiable: no\n"
        "empty_shell_risk: no\n"
        "live_checks: NONE\n"
        "```"
    )


def write_parsed_brief(path: Path, *, unparsed: bool,
                       rec: rb.BodyChangeReviewBriefV1 | None) -> rb.BodyChangeReviewBriefV1 | None:
    """Unparsed round-up answer → no line. Same early return Hub uses before append."""
    if unparsed or rec is None:
        return None
    return rb.append(path, rec)


def _lie(**over) -> rb.BodyChangeReviewBriefV1:
    """A line that skipped the writer. The judge must still fail it."""
    base = dict(
        brief_id="rb:12:handbuilt0", pr_number=12, thread_id="th-1", turn_id="turn-lie",
        round_index=1, written_at="2026-12-06T00:00:00+00:00", body_map=[_hub()],
        flags=rb.BriefFlagsV1(), impact=None, claims=[], mapped_head_sha="abc123", files=[HUB_FILE],
    )
    base.update(over)
    return rb.BodyChangeReviewBriefV1(**base)


def _check(name: str, good: bool, detail: str) -> bool:
    print(f"  {'ok  ' if good else 'FAIL'} {name}: {detail}")
    return good


def run_cases() -> int:
    # The writer logs the rejection. The case lines below are the result.
    logging.getLogger("orion.body_atlas.review_briefs").setLevel(logging.ERROR)
    ok = True
    judged: list[BriefResult] = []
    gap = _gap_from_mapper()

    new_svc = _build(
        turn_id="turn-gap", body_map=[gap], files=[NEW_FILE],
        fence={
            "impact": f"[pr_diff {NEW_FILE}] This adds a service the atlas does not know yet.",
            "organs": [], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    got = judge(new_svc, name="atlas_gap new service")
    judged.append(got)
    ok &= _check(
        "atlas_gap new service",
        not got.failed and new_svc.impact is not None and new_svc.flags.atlas_gap
        and not new_svc.flags.fence_organs_rejected and new_svc.claims[0].refs == [NEW_FILE],
        "impact kept, atlas_gap, refs " + (", ".join(got.failed) or "resolve"),
    )

    narrow = _build(
        turn_id="turn-narrow", body_map=[gap, _hub()],
        fence={
            "impact": f"[pr_diff {HUB_FILE}] The hub file changed in this diff.",
            "organs": [FOREIGN], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    narrow_j = judge(narrow, name="narrow atlas_gap")
    judged.append(narrow_j)
    ok &= _check(
        "narrow atlas_gap + hub, foreign organ",
        narrow.impact is None and narrow.flags.fence_organs_rejected and narrow.flags.atlas_gap
        and not narrow.claims and not narrow_j.failed,
        "impact null, fence_organs_rejected, judge " + (", ".join(narrow_j.failed) or "passes the code record"),
    )

    mismatch = _build(
        turn_id="turn-mismatch",
        fence={
            "impact": f"[pr_diff {HUB_FILE}] The hub file changed in this diff.",
            "organs": [FOREIGN], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    mismatch_j = judge(mismatch, name="organ mismatch")
    judged.append(mismatch_j)
    ok &= _check(
        "organ mismatch",
        mismatch.impact is None and mismatch.flags.fence_organs_rejected and not mismatch.claims
        and not mismatch_j.failed,
        "impact null, fence_organs_rejected",
    )

    kept = _build(turn_id="turn-kept")
    kept_j = judge(kept, name="factual labels")
    judged.append(kept_j)
    rates_ok = kept_j.claims.get("pr_diff") == [1, 1] and not kept_j.failed and kept.impact is not None
    ok &= _check("factual labels resolve", rates_ok, f"claims {kept_j.claims} failed {kept_j.failed or 'nothing'}")

    both = _build(
        turn_id="turn-both",
        fence={
            "impact": (
                f"[pr_diff {HUB_FILE}] The hub peels the fence before it posts the comment. "
                "[review_answer] I read that file in the diff."
            ),
            "organs": [HUB], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    both_j = judge(both, name="review_answer")
    judged.append(both_j)
    ok &= _check(
        "review_answer needs no file ref",
        both_j.claims.get("pr_diff") == [1, 1] and both_j.claims.get("review_answer") == [1, 1]
        and not both_j.failed,
        f"claims {both_j.claims}",
    )

    code = _build(turn_id="turn-code", body_map=[], files=["scripts/check.py"], fence=None)
    code_j = judge(code, name="code-only")
    judged.append(code_j)
    ok &= _check(
        "code-only impact null",
        code.impact is None and not code.claims and code.flags.no_body_impact and not code_j.failed,
        "code record, judge passes",
    )

    reflected_brief = _build(
        turn_id="turn-reflect",
        fence={
            "impact": "[reflection] I may notice this change later on.",
            "organs": [], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    reflected = (
        reflected_brief.impact is None and reflected_brief.flags.claims_refused
        and "reflection alone" in (reflected_brief.refusal_reason or "")
    )
    lie_reflect = _lie(
        impact="[reflection] I may notice this change later on.",
        claims=[rb.ClaimV1(sentence_idx=0, label="reflection", refs=[])],
    )
    lie_r = judge(lie_reflect, name="reflection lie")
    ok &= _check(
        "reflection-only cannot pass",
        reflected and [f.split(":")[0] for f in lie_r.failed] == ["reflection"],
        f"writer stored a code record; stored line failed {lie_r.failed or 'nothing'}",
    )

    cross = _build(
        turn_id="turn-cross",
        body_map=[gap, _hub()],
        files=[NEW_FILE],
        fence={
            "impact": f"[pr_diff {NEW_FILE}] This adds a service the atlas does not know yet.",
            "organs": [HUB], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
        },
    )
    cross_j = judge(cross, name="cross-group organ")
    judged.append(cross_j)
    ok &= _check(
        "hub organ does not cover only the new service path",
        cross.impact is None and cross.flags.fence_organs_rejected and not cross.claims
        and HUB in (cross.refusal_reason or "") and not cross_j.failed,
        "impact null, organ not bound to the cited path",
    )

    lie_ref = _lie(
        impact="[pr_diff] The hub file changed in this diff.",
        claims=[rb.ClaimV1(sentence_idx=0, label="pr_diff", refs=["services/not-in-the-pr/app/x.py"])],
    )
    lie_f = judge(lie_ref, name="bad ref")
    ok &= _check(
        "stored pr_diff ref outside the PR",
        [f.split(":")[0] for f in lie_f.failed] == ["refs"] and lie_f.claims.get("pr_diff") == [0, 1],
        f"failed {lie_f.failed or 'nothing'}",
    )

    lie_organ = _lie(
        impact=f"[pr_diff] My {FOREIGN_HEX} changed in this diff.",
        claims=[rb.ClaimV1(sentence_idx=0, label="pr_diff", refs=[HUB_FILE])],
    )
    lie_o = judge(lie_organ, name="organ lie")
    ok &= _check(
        "stored impact names an organ off the map",
        [f.split(":")[0] for f in lie_o.failed] == ["organs"],
        f"failed {lie_o.failed or 'nothing'}",
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = rb.ledger_path(Path(tmp))
        fence = _fence_text()
        [unparsed] = core.parse_roundup_reply(f"no heading here\n\n{fence}", ["t1"])
        tempting = _build(turn_id="turn-unparsed")
        written = write_parsed_brief(path, unparsed=unparsed.unparsed, rec=tempting)
        records, skipped = rb.load(path)
        ok &= _check(
            "unparsed writes nothing",
            unparsed.unparsed and unparsed.body_change_fence is None and written is None
            and records == [] and skipped == 0 and not path.exists(),
            "parser marked unparsed, ledger has no line",
        )
        [parsed] = core.parse_roundup_reply(f"### thread:t1\nNO QUESTIONS\n\n{fence}\n", ["t1"])
        built = _build(turn_id="turn-parsed", fence=parsed.body_change_fence, no_questions=parsed.no_questions)
        stored = write_parsed_brief(path, unparsed=parsed.unparsed, rec=built)
        records, skipped = rb.load(path)
        ok &= _check(
            "parsed answer writes one brief",
            (not parsed.unparsed) and parsed.body_change_fence is not None and stored is not None
            and stored.impact is not None and len(records) == 1 and skipped == 0,
            f"live {len(records)}",
        )

        first = _build(turn_id="turn-twice")
        second = _build(
            turn_id="turn-twice",
            fence={
                "impact": f"[pr_diff {HUB_FILE}] A second wording of the same hub change.",
                "organs": [HUB], "unverifiable": False, "empty_shell_risk": False, "live_checks": [],
            },
        )
        rb.append(path, first)
        returned = rb.append(path, second)
        live = rb.live(rb.load(path)[0])
        ok &= _check(
            "double write one live brief",
            returned.brief_id == first.brief_id and returned.impact == first.impact
            and live.get("turn-twice") is not None and live["turn-twice"].impact == first.impact
            and sum(1 for r in rb.load(path)[0] if r.turn_id == "turn-twice") == 1,
            f"live turns {sorted(live)}",
        )

    from orion.dig.body_map import privacy_denylist
    from orion.privacy.personal_terms import line_hits

    hashes = privacy_denylist(_REPO)
    public = f"[pr_diff {HUB_FILE}] This is how I show Juniper the hub route changed in this diff."
    ok &= _check(
        "public juniper sentence survives the real denylist",
        hashes is not None and not line_hits(public, hashes),
        "whole-word match against the hash file; a private word is not stored in this eval",
    )

    print(f"briefs judged: {len(judged)}")
    for label in ("pr_diff", "review_answer"):
        resolved = sum(r.claims.get(label, [0, 0])[0] for r in judged)
        total = sum(r.claims.get(label, [0, 0])[1] for r in judged)
        rate = f" ({resolved / total:.0%})" if total else ""
        print(f"  {label:14s} claims whose refs resolve: {resolved}/{total}{rate}")
    for check in CHECKS:
        bad = [r for r in judged if any(f.startswith(check + ":") for f in r.failed)]
        print(f"  {check:14s} planted briefs passing: {len(judged) - len(bad)}/{len(judged)}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    del argv
    return run_cases()


if __name__ == "__main__":
    raise SystemExit(main())
