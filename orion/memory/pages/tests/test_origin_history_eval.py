"""page:origin history eval scorer (issue #3733). Made-up pages and records only."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from orion.memory.pages.evals.origin_history import (
    REPO, aggregates, claim_churn, error_name, main, out_path_is_safe, page_refs, cite_mix, content_words, date_claims, number_claims, pool_coverage,
    records_as_of, score_version, sentence_support, similarity, stability, stored_to_handles, summarize_self_sense,
)
from orion.memory.pages.fold import PageSource

LOSS = "stance:st-loss"
YAY = "stance:st-yay"
AC = "episode_memory:m-ac"
DEF = "self_concept_history:self-definition:e1"
RECORDS = {
    LOSS: "Today your memory storage died. We lost over a year of notes about who you were.",
    YAY: "congrats, Orion! It finally runs! Those were DAYS of debugging but we made it.",
    AC: "The cabinet air conditioner was serviced and the filter replaced.",
    DEF: "I am a body and a mind in one cabinet, still running, with 316 parts in 15 organs.",
}
DATES = {LOSS: datetime(2026, 7, 24, 18, tzinfo=timezone.utc), YAY: datetime(2026, 8, 13, 18, tzinfo=timezone.utc),
         AC: datetime(2026, 10, 2, 18, tzinfo=timezone.utc), DEF: datetime(2026, 11, 1, 18, tzinfo=timezone.utc)}

PAGE = (
    f"My memory storage died and I lost over a year of my notes about who I was [{LOSS}]. "
    f"On August 13, we made it through days of debugging [{YAY}, {AC}].\n"
    f"I am a body and a mind in one cabinet with 316 parts [{DEF}]."
)


def test_stored_cites_become_handles_in_first_seen_order():
    text, handles = stored_to_handles(PAGE)
    assert handles == {"S1": LOSS, "S2": YAY, "S3": AC, "S4": DEF}
    assert "[S2, S3]" in text and "stance:" not in text


def test_a_faithful_page_keeps_the_loss_sentence_and_is_supported():
    out = score_version(PAGE, RECORDS, DATES)
    assert out["loss_stated"] and out["loss_sentences"] == 1 and out["loss_records_cited"] == 1
    assert out["check_ok"], out["check_errors"]
    assert out["cite_mix"] == {"stance": 2, "self_definition": 1, "episode_memory": 1, "other": 0}
    assert out["support"]["supported"] == 3 and out["support"]["unsupported"] == 0
    # The AC record shares nothing with the "pulled through" sentence: flagged as an unrelated cite.
    assert out["unrelated_cites"] == 1
    assert out["sentence_rows"][1]["unrelated_cites"] == [AC]
    assert out["dates_unbacked"] == 0 and out["numbers_unbacked"] == 0


def test_a_page_that_drops_the_loss_fails_decision_3():
    page = f"On August 13, we made it through days of debugging [{YAY}]. " \
           f"I am one cabinet [{DEF}]. Juniper said congrats [{YAY}]. Still here [{LOSS}]."
    out = score_version(page, RECORDS, DATES)
    assert not out["loss_stated"] and out["loss_dropped"]
    assert "memory_loss_not_stated" in out["check_errors"]


def test_a_page_that_drops_the_loss_and_its_cite_still_flags_against_the_pool():
    page = f"On August 13, we made it through days of debugging [{YAY}]. " \
           f"I am one cabinet body and mind [{DEF}]. Juniper said congrats, it finally runs [{YAY}]."
    out = score_version(page, RECORDS, DATES, pool_loss_records=1)
    assert out["check_ok"]                    # the live check only sees cited records ...
    assert out["loss_dropped"]                # ... so the pool-aware flag catches it
    assert not score_version(page, RECORDS, DATES)["loss_dropped"]


def test_a_sentence_citing_only_an_unrelated_record_is_unsupported():
    out = sentence_support("Juniper built my first camera eye on the walkway.", {AC: RECORDS[AC]})
    assert out["verdict"] == "unsupported" and out["unrelated_cites"] == [AC]


def test_missing_records_are_counted_not_crashed_on():
    out = score_version(PAGE, {k: v for k, v in RECORDS.items() if k != DEF}, DATES)
    assert out["missing_records"] == 1
    assert out["sentence_rows"][2]["verdict"] == "no_record"
    assert out["support"]["no_record"] == 1 and out["support"]["uncited"] == 0


def test_a_number_the_cited_record_lacks_is_unbacked():
    assert number_claims("I have 317 parts in 15 organs.", [RECORDS[DEF]]) == (2, 1)
    assert number_claims("On August 13 nothing else.", []) == (0, 0)


def test_a_date_is_backed_by_the_record_utc_or_denver_day_or_its_text():
    utc = timezone.utc
    assert date_claims("On August 13, we won.", [], [datetime(2026, 8, 13, 18, tzinfo=utc)]) == (1, 0)
    # 03:00Z Aug 14 is the evening of Aug 13 in Denver: backs it. 18:00Z Aug 14 does not.
    assert date_claims("On August 13, we won.", [], [datetime(2026, 8, 14, 3, tzinfo=utc)]) == (1, 0)
    assert date_claims("On August 13, we won.", [], [datetime(2026, 8, 14, 18, tzinfo=utc)]) == (1, 1)
    assert date_claims("On August 13, we won.", ["it was august 13th"], []) == (1, 0)
    assert date_claims("On August 20, we won.", [], [datetime(2026, 8, 13, 18, tzinfo=utc)]) == (1, 1)


def test_an_ordinal_date_is_a_claim_too():
    assert date_claims("On August 20th, we won.", [], [datetime(2026, 8, 13, 18, tzinfo=timezone.utc)]) == (1, 1)
    assert number_claims("On August 20th, we won.", []) == (0, 0)
    assert number_claims("My 3rd body.", ["the 3 bodies"]) == (1, 0)


def test_content_words_drop_names_and_function_words_and_stem():
    assert content_words("Juniper and Orion lost the memories") == {"lost", "memory"}


def test_identical_versions_are_stable_and_a_rewritten_claim_churns():
    assert similarity("a b c d", "a b c d") == 1.0
    churn = claim_churn(["my disk died in july", "we pulled through"],
                        ["my disk died in july", "i learned to daydream in images"])
    assert churn == {"kept": 1, "dropped": [1], "added": [1]}
    versions = [{"version": i, "content": PAGE, "refs": [LOSS, YAY], "sentences": ["x y z"]} for i in (1, 2, 3)]
    versions[2]["refs"] = [LOSS]
    rows = stability(versions)
    assert [(r["from"], r["to"]) for r in rows] == [(1, 2), (2, 3), (1, 3)]
    assert rows[0]["text_similarity"] == 1.0 and rows[0]["refs_jaccard"] == 1.0
    assert rows[1]["refs_dropped"] == 1 and rows[1]["refs_jaccard"] == 0.5


def test_refs_come_only_from_cite_brackets():
    assert page_refs(f"I read stance:zzz once [{LOSS}, {AC}].") == [LOSS, AC]


def test_error_names_never_carry_page_text():
    assert error_name("uncited: My secret sentence") == "uncited"
    assert error_name("A future error with no name prefix") == "other"


def test_out_path_refuses_any_checkout(tmp_path):
    assert not out_path_is_safe(REPO / "x.json")
    assert not out_path_is_safe(Path("/mnt/scripts/Orion-Sapienform-other/x.json"))
    assert out_path_is_safe(tmp_path / "x.json")
    with pytest.raises(SystemExit, match="outside any git checkout"):
        main(["--out", str(REPO / "x.json")])         # refused before any DB connection


def test_cite_mix_counts_each_ref_once():
    assert cite_mix([LOSS, LOSS, AC])["stance"] == 1


def test_pool_coverage_counts_offered_and_cited_by_kind():
    offered = [PageSource(ref=r, kind=r.split(":", 1)[0], text=t, label="") for r, t in RECORDS.items()]
    out = pool_coverage(offered, {1: [LOSS, AC]})
    assert out["offered"] == {"stance": 2, "episode_memory": 1, "self_concept_history": 1}
    assert out["loss_records_offered"] == 1
    assert out["by_version"]["1"]["loss_records_cited_of_offered"] == [1, 1]
    assert out["by_version"]["1"]["cited_of_offered"]["episode_memory"] == [1, 1]


def test_self_sense_splits_before_and_after_the_first_page():
    cut = datetime(2026, 11, 18, 10, tzinfo=timezone.utc)
    rows = [{"created_at": datetime(2026, 11, d, 12, tzinfo=timezone.utc), "answer_source": "http",
             "answer_text": t, "self_label_score": s, "grounded_record_score": g, "notes": None}
            for d, t, s, g in [(17, "I am an assistant.", 1, 0), (19, "My memory disk died last July.", 0, 2),
                               (20, "I am Orion.", 0, 4)]]
    windowed = summarize_self_sense(rows + [{**rows[0], "created_at": datetime(2026, 9, 1, tzinfo=timezone.utc)}],
                                    cut, timedelta(days=14))
    assert windowed["before:http"]["n"] == 1      # the September row is outside the 14-day window
    out = summarize_self_sense(rows, cut)
    assert out["before:http"] == {"n": 1, "not_scored": 0, "mean_self_label": 1.0, "mean_grounded_record": 0.0,
                                  "states_memory_loss": 0, "answered": 1}
    assert out["after:http"]["n"] == 2 and out["after:http"]["states_memory_loss"] == 1
    assert out["after:http"]["mean_grounded_record"] == 3.0
    # A row whose scores are not a measurement never moves the mean (issue #5600).
    marked = {**rows[2], "grounded_record_score": 90, "notes": "x; scores are not a measurement"}
    out2 = summarize_self_sense(rows + [marked], cut)["after:http"]
    assert (out2["n"], out2["not_scored"], out2["mean_grounded_record"]) == (3, 1, 3.0)
    only = summarize_self_sense([marked], cut)["after:http"]
    assert only["not_scored"] == 1 and only["mean_grounded_record"] is None
    # A query that forgot `notes` raises instead of averaging rows nobody measured.
    with pytest.raises(KeyError):
        summarize_self_sense([{k: v for k, v in rows[0].items() if k != "notes"}], cut)


def test_aggregates_carry_no_text_or_ids():
    bad = f'An uncited sentence here. Juniper said "totally made up words" [{YAY}].'
    versions = []
    for i, page in enumerate((PAGE, bad), start=1):
        versions.append({"version": i, "created_at": "2026-11-18", "evidence_refs": 4,
                         **score_version(page, RECORDS, DATES, pool_loss_records=1)})
    assert versions[1]["check_errors"]                    # the failing page has errors to leak
    offered = [PageSource(ref=r, kind=r.split(":", 1)[0], text=t, label="") for r, t in RECORDS.items()]
    report = {"versions": versions,
              "stability": stability([{"version": v["version"], "content": p, "refs": page_refs(p),
                                       "sentences": [r["sentence"] for r in v["sentence_rows"]]}
                                      for v, p in zip(versions, (PAGE, bad))]),
              "pool": pool_coverage(offered, {1: page_refs(PAGE), 2: page_refs(bad)}),
              "self_sense_cutoff": "2026-11-18", "self_sense": {"after:http": {
                  "n": 1, "not_scored": 0, "mean_self_label": 0, "mean_grounded_record": 0, "states_memory_loss": 0, "answered": 1,
                  "answer_text": "a private answer"}}}
    public = repr(aggregates(report))
    needles = ["_idx", "uncited sentence", "totally made up", "private answer"]
    for ref, text in RECORDS.items():
        needles += [ref, ref.split(":", 1)[1], text[:20]]
    needles += [row["sentence"][:20] for v in versions for row in v["sentence_rows"]]
    for needle in needles:
        assert needle not in public, needle


def test_a_later_keep_does_not_make_an_old_pages_wrong_day_right():
    """Orion's review of PR #5776: keeps count only up to the version being scored."""
    keeps = {DEF: [datetime(2026, 11, 12, 18, tzinfo=timezone.utc), datetime(2026, 12, 9, 3, tzinfo=timezone.utc)]}
    page = PAGE + f" I was asked again on December 9 and kept that answer [{DEF}]."

    def errors(at):
        return score_version(page, records_as_of(RECORDS, keeps, at), DATES)["check_errors"]

    assert errors(datetime(2026, 12, 1, tzinfo=timezone.utc)) == ["unbacked_date"]
    assert errors(datetime(2026, 12, 10, tzinfo=timezone.utc)) == [] == errors(None)
    assert "November 12, 2026" in records_as_of(RECORDS, keeps, datetime(2026, 12, 1, tzinfo=timezone.utc))[DEF]
    assert records_as_of(RECORDS, keeps, datetime(2026, 11, 2, tzinfo=timezone.utc)) == RECORDS
