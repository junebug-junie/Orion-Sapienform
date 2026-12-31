"""The Curiosity page's render logic, executed rather than eyeballed.

The render functions run under node against fixture payloads, with
`document` stubbed, so the assertions are on the HTML the page would produce.
Layout and paint are still unverified by anything but looking at the page.

What this guards (design doc 2026-09-22-curiosity-tab-redesign, acceptance
checks 5 and 6): the page has no path that grows with the total number of
runs ever; the three lines are named in plain words; a run is addressable
by `#run=<id>`; and a poll that returns the same payload touches no DOM.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "services" / "orion-hub" / "templates" / "curiosity_atlas.html"
)
_HUB = Path(__file__).resolve().parents[1] / "services" / "orion-hub"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is not available on this host"
)

_IDS = ["updated", "banners", "tiles", "strip", "strip-range", "strip-note", "legend",
        "line-chips", "strip-older", "strip-newer",
        "story", "story-note", "self-current", "self-lived-wrap", "self-lived-summary",
        "self-lived", "self-history-wrap", "self-history-summary", "self-history",
        "priors", "priors-note", "toggle-closed", "prior-filter", "briefs-summary",
        "peer-briefs-table", "refresh", "run-now", "run-now-msg", "self-run-now",
        "self-run-now-msg", "urgent-question", "urgent-run", "urgent-run-msg", "urgent-list",
        "urgent-note", "focus-pending", "focus-msg"]

_HARNESS = """
const ELS = {};
const mk = (id) => ({ id, innerHTML: "", textContent: "", hidden: false, value: "",
  classList: { toggle(){}, add(){}, remove(){} },
  addEventListener(){}, setAttribute(){}, getAttribute(){ return "false"; } });
for (const id of __IDS__) ELS[id] = mk(id);
globalThis.document = {
  getElementById: (id) => ELS[id] || mk(id),
  addEventListener(){}, querySelectorAll(){ return []; }, hidden: false,
};
globalThis.window = globalThis;
globalThis.location = { hash: "" };
globalThis.history = { replaceState(){} };
globalThis.fetch = async () => { throw new Error("fetch is not available in the harness"); };
__SCRIPT__
const fx = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = { renders: {} };
if (fx.runs) {
  out.renders.first = applyRuns(fx.runs, fx.now || Date.now());
  out.renders.second = applyRuns(JSON.parse(JSON.stringify(fx.runs)), fx.now || Date.now());
  if (fx.runs_changed) out.renders.third = applyRuns(fx.runs_changed, fx.now || Date.now());
}
if (fx.atlas) { applyAtlas(fx.atlas); if (fx.show_closed) { state.showClosed = true; renderPriors(fx.atlas); }
  if (fx.filter) { state.filter = fx.filter; renderPriors(fx.atlas); }
  if (fx.toggles) { out.toggled = [];
    for (const id of fx.toggles) { togglePriorClaim(id); out.toggled.push(ELS.priors.innerHTML); }
    if (fx.atlas_changed) { applyAtlas(fx.atlas_changed); out.toggled.push(ELS.priors.innerHTML); } } }
if (fx.story) renderStory(fx.story);
if (fx.urgent) renderUrgent(fx.urgent);
for (const k of Object.keys(ELS)) out[k] = ELS[k].innerHTML || ELS[k].textContent;
console.log(JSON.stringify(out));
"""


def _script() -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    script = re.search(r"<script>\n(.*?)\n</script>", html, re.S)
    assert script, "no <script> block in the template"
    js = script.group(1)
    # Drop the bootstrap only: `boot()` wires listeners and starts the poll.
    js = re.sub(r"^boot\(\);\s*$", "", js, flags=re.M)
    assert "boot();" not in js
    return js


def _render(fixture: dict, tmp_path: Path) -> dict:
    hp = tmp_path / "harness.js"
    hp.write_text(_HARNESS.replace("__SCRIPT__", _script()).replace("__IDS__", json.dumps(_IDS)), encoding="utf-8")
    fp = tmp_path / "fixture.json"
    fp.write_text(json.dumps(fixture), encoding="utf-8")
    proc = subprocess.run(["node", str(hp), str(fp)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr[:3000]
    return json.loads(proc.stdout)


NOW_MS = int(time.time() * 1000)


def _run(**over) -> dict:
    base = {
        "run_id": "446ddd7165d5", "line": "investigate", "line_known": True,
        "plain_line_label": "World question", "started_at": NOW_MS - 3_600_000,
        "started_from": "admission", "finished_at": NOW_MS - 600_000, "duration_sec": 3000.0,
        "accepted_at": NOW_MS - 3_600_000, "admitted_at": NOW_MS - 2_000_000, "lane": "agent",
        "lane_wait_sec": 1600.0, "active_sec": 1400.0, "retries": 0, "anomalies": {},
        "status": "completed", "attempts": 1, "error": "", "hops": 2, "findings": 1, "revisions": 1,
        "prior_touched": {"prior_id": "p1", "claim": "who matters", "from": 0.6, "to": 0.68,
                          "from_status": "revised", "to_status": "supported"},
        "reach_out": {"wanted": False, "why": "", "decision": None, "gate": None, "decided_at": None,
                      "sent_at": None, "composed_text": "", "reply": None, "can_reply": False},
        "journal_entry_id": "j", "finding_text": "f", "self_written": None, "self_sense": None,
        "harness": None, "outcome_kind": "finished",
    }
    base.update(over)
    return base


def _runs(runs=None, **over) -> dict:
    base = {
        "available": True, "window_days": 14, "line": "all",
        "until_is_now": True, "has_older": True, "has_newer": False,
        "since_ms": NOW_MS - 14 * 86400000, "until_ms": NOW_MS,
        "stores": {"postgres": "ok", "graph": "ok"},
        "runs": runs if runs is not None else [_run()],
        "reach_outs": {"wanted": 6, "sent": 0, "blocked_by": {"blocked:daily_cap": 4}, "top_block_reason": "blocked:daily_cap", "not_recorded": 2},
        "totals": {"investigate": 1, "self_inquiry": 0, "self_sense_eval": 0},
        "schedule": {"available": True, "local_date": "2026-09-22", "tz": "America/Denver",
                     "runs_seen_today": {"investigate": 2, "self_inquiry": 1, "self_sense_eval": 4},
                     "lines": {
                         "investigate": {"enabled": True, "daily_cap": 3, "cooldown_sec": 14400.0, "runs_today": 2,
                                         "last_at": None, "next_eligible_at": None},
                         "self_inquiry": {"enabled": True, "daily_cap": 3, "cooldown_sec": 7200.0, "runs_today": 1,
                                          "last_at": None, "next_eligible_at": None},
                         "self_sense_eval": {"enabled": True, "daily_cap": 7, "cooldown_sec": 10800.0, "runs_today": 4,
                                             "last_at": None, "next_eligible_at": None},
                     }},
    }
    base.update(over)
    return base


def _atlas(priors=None, **over) -> dict:
    base = {"available": True, "live_total": 1, "closed_total": 0, "pool_is_dead": False,
            "history_recorded": True, "priors": priors or [], "revisions": [], "peer_briefs": [],
            "self": {"available": True, "current": {"version": 3, "created_at": None, "content": "I am the loop.",
                                                    "evidence_refs": [], "produced_by": "curiosity_self_inquiry"},
                     "history": [], "lived_answers": [], "journal_entries": [], "latest_eval_run_id": None, "latest_eval": []}}
    base.update(over)
    return base


def _prior(**over) -> dict:
    base = {"prior_id": "p1", "claim": "a live claim", "confidence": 0.68, "status": "supported",
            "times_tested": 2, "is_closed": False, "created_by_run": "r1", "last_run_id": "446ddd7165d5",
            "formed_from": "", "last_tested_at": "", "last_tested_at_ms": NOW_MS - 1000, "why": "",
            "trajectory": [{"run_id": "", "confidence": 0.6, "status": "revised", "recorded": True, "written_at": None},
                           {"run_id": "446ddd7165d5", "confidence": 0.68, "status": "supported", "recorded": True, "written_at": NOW_MS - 1000}]}
    base.update(over)
    return base


# --- the page is bounded and names its parts in plain words -----------------


def test_the_three_lines_are_named_in_plain_words_and_the_old_unbounded_panels_are_gone() -> None:
    page = TEMPLATE.read_text(encoding="utf-8")
    for label in ("World question", "Self question", "Self-sense check"):
        assert label in page, label
    assert 'id="strip"' in page and 'id="story"' in page
    assert 'id="line-chips"' in page and 'id="strip-older"' in page and 'id="strip-newer"' in page
    assert "strip-days" not in page
    assert "/curiosity/api/runs?days=" in page or "runsUrl" in page or "line=" in page
    assert 'id="growth"' not in page and "What each run added" not in page
    assert 'id="priors-table"' not in page
    assert "<h2>Every prior</h2>" not in page and 'id="priors-table"' not in page
    assert "renderGrowth" not in page and "total_added" not in page
    assert "{{HUB_UI_ASSET_VERSION}}" in page


def test_the_page_fetches_the_two_run_endpoints_and_routes_by_hash() -> None:
    page = TEMPLATE.read_text(encoding="utf-8")
    assert "days=${DAYS}" in page and "/curiosity/api/runs?" in page
    assert "/curiosity/api/run/" in page
    assert "/curiosity/api/atlas" in page
    assert "hashchange" in page and "location.hash" in page
    assert "until=" in page and "pageOlder" in page and "setLine" in page
    assert "payloadHash" in page and "state.runsHash" in page, "the hash-compare guard"


def test_strip_shows_line_chips_and_paged_range(tmp_path) -> None:
    until = NOW_MS - 14 * 86400000
    since = until - 14 * 86400000
    out = _render({"runs": _runs(
        until_is_now=False, has_older=True, has_newer=True,
        until_ms=until, since_ms=since,
        line="investigate",
    ), "now": NOW_MS}, tmp_path)
    assert "data-line=\"all\"" in out["line-chips"]
    assert "World question" in out["line-chips"]
    assert "Self-sense check" in out["line-chips"]
    assert "last 14 days" not in out["strip-range"]
    assert out["strip-range"]


def test_a_poll_with_an_unchanged_payload_touches_no_dom(tmp_path) -> None:
    """Acceptance check 6. The previous page rewrote eight sections every
    60s and lost every open disclosure and scroll position."""
    changed = _runs(runs=[_run(), _run(run_id="second", line="self_inquiry", plain_line_label="Self question")])
    out = _render({"runs": _runs(), "runs_changed": changed}, tmp_path)
    assert out["renders"] == {"first": True, "second": False, "third": True}


def test_the_budget_tiles_say_n_of_cap_per_line_and_flag_a_traceless_run(tmp_path) -> None:
    out = _render({"runs": _runs()}, tmp_path)
    tiles = out["tiles"]
    assert "World questions" in tiles and "Self questions" in tiles and "Self-sense checks" in tiles
    assert re.search(r"2<span class=\"unit\">of 3 today", tiles)
    assert re.search(r"4<span class=\"unit\">of 7 today", tiles)
    assert "0<span class=\"unit\">of 6 sent" in tiles
    assert "most blocked by daily cap" in tiles
    assert "2 with no decision recorded" in tiles
    assert "left no trace" not in tiles, "counter 2, stores 2: nothing missing"


def test_a_counter_ahead_of_the_stores_is_named_on_the_tile(tmp_path) -> None:
    runs = _runs()
    runs["schedule"]["runs_seen_today"] = {"investigate": 1}
    out = _render({"runs": runs}, tmp_path)
    assert "counter says 2, the stores show 1: 1 left no trace" in out["tiles"]


def test_the_strip_has_fourteen_days_and_one_chip_per_run_by_line_and_outcome(tmp_path) -> None:
    runs = _runs(runs=[
        _run(),
        _run(run_id="dead", status="failed", outcome_kind="died", error="rpc:TimeoutError", retries=1),
        _run(run_id="ask", outcome_kind="reached_out_blocked",
             reach_out={"wanted": True, "why": "w", "decision": "blocked:daily_cap", "gate": "daily_cap",
                        "decided_at": None, "sent_at": None, "composed_text": "", "reply": None}),
        _run(run_id="sense", line="self_sense_eval", plain_line_label="Self-sense check"),
        _run(run_id="undated", started_at=None, finished_at=None, accepted_at=None, admitted_at=None),
    ])
    out = _render({"runs": runs, "now": NOW_MS}, tmp_path)
    strip = out["strip"]
    assert strip.count('class="day') == 14
    assert strip.count('data-run="') == 4, "an undated run is on no day"
    assert 'class="chip line-investigate glyph-finished' in strip
    assert 'class="chip line-investigate glyph-died' in strip and "has-retries" in strip
    assert 'glyph-reached_out_blocked' in strip and "reach-out: blocked:daily_cap" in strip
    assert 'chip line-self_sense_eval' in strip
    assert "1 with no clock, not shown" in out["strip-note"]
    assert "World question" in out["legend"] and "retried at least once" in out["legend"]


def test_the_story_prints_a_relative_clock_the_lane_wait_and_the_reach_out_decision(tmp_path) -> None:
    run = _run(reach_out={"wanted": True, "why": "the repair step recorded its own prompt",
                          "decision": "blocked:daily_cap", "gate": "daily_cap", "decided_at": NOW_MS,
                          "sent_at": None, "composed_text": "", "reply": None}, retries=1,
               anomalies={"run.checkpoint_resume_failed": 12})
    story = {
        "available": True, "found": True, "run": run, "readings_available": False, "harness": None,
        "journal_body": "the journal prose",
        "timeline": [
            {"at": run["accepted_at"], "offset_sec": 0.0, "kind": "lifecycle", "attempt": None, "status": "accepted", "node": ""},
            {"at": run["accepted_at"], "offset_sec": 0.1, "kind": "lifecycle", "attempt": None, "status": "waiting", "node": "", "lane": "agent"},
            {"at": run["admitted_at"], "offset_sec": 1600.0, "kind": "lifecycle", "attempt": None, "status": "admitted", "node": "", "lane": "agent", "wait_sec": 1600.0},
            {"at": run["admitted_at"] + 1000, "offset_sec": 1601.0, "kind": "role_choice", "attempt": None, "choice": "local_crawl", "why": "queue pressure was high"},
            {"at": run["admitted_at"] + 714000, "offset_sec": 2314.0, "kind": "hop", "attempt": 1, "n": 1, "note": "first note", "readings": []},
            {"at": run["admitted_at"] + 720000, "offset_sec": 2320.0, "kind": "lifecycle", "attempt": None, "status": "retrying", "node": "harness_turn", "error": "no_final_frame"},
            {"at": run["admitted_at"] + 730000, "offset_sec": 2330.0, "kind": "attempt", "attempt": 2, "n": 1},
            {"at": run["admitted_at"] + 731000, "offset_sec": 2331.0, "kind": "hop", "attempt": 2, "n": 1, "note": "again", "readings": []},
            {"at": None, "offset_sec": None, "kind": "finding", "attempt": None, "text": "the finding", "evidence": "psql"},
            {"at": run["admitted_at"] + 740000, "offset_sec": 2340.0, "kind": "revision", "attempt": None, "prior_id": "p1", "claim": "who matters", "from": 0.6, "to": 0.68, "from_status": "revised", "to_status": "supported"},
            {"at": run["finished_at"], "offset_sec": 3000.0, "kind": "outcome", "attempt": None, "continue_line": True, "continue_note": "read the 7 rows", "reach_out": True, "reach_out_why": "the repair step recorded its own prompt"},
            {"at": run["finished_at"], "offset_sec": 3000.0, "kind": "lifecycle", "attempt": None, "status": "completed", "node": "finish"},
            {"at": NOW_MS, "offset_sec": 3600.0, "kind": "outreach", "attempt": None, "decision": "blocked:daily_cap", "gate": "daily_cap", "composed_text": "", "sent_at": None},
        ],
    }
    out = _render({"story": story}, tmp_path)
    s = out["story"]
    assert "+0:00" in s and "+26:40" in s and "+38:34" in s and "+50:00" in s
    assert "waiting for the agent lane" in s
    assert "got the agent lane</span> after 27 min waiting" in s
    assert "waited 27 min for the agent lane" in s and "ran 23 min" in s
    assert "hop 1</span>" in s and "(attempt 2)" in s and "── attempt 2 ──" in s
    assert "turn died, retrying</span> at harness_turn" in s
    assert "1 retry" in s and "12 checkpoint resume failed" in s
    assert 'class="t unk"' in s, "an undated finding is printed with no offset, not a fake one"
    assert "prior 0.60 → 0.68</span>, revised → supported" in s
    assert "blocked: daily cap" in s
    assert "reach-out:</span> wanted — <span class=\"txt\">the repair step recorded its own prompt" in s
    assert "reply:</span> —" in s
    assert "No supervisor readings" in s
    assert "harness timing: not recorded" in s
    assert "Journal entry" in s and "the journal prose" in s


def test_a_pause_for_urgent_work_reads_as_a_pause_not_a_failure(tmp_path) -> None:
    run = _run()
    story = {
        "available": True, "found": True, "run": run, "readings_available": False, "harness": None,
        "timeline": [
            {"at": run["admitted_at"], "offset_sec": 1600.0, "kind": "lifecycle", "attempt": None,
             "status": "preempted", "node": "", "lane": "agent"},
        ],
    }
    s = _render({"story": story}, tmp_path)["story"]
    assert "paused for urgent work" in s and "agent lane" in s
    assert "k-failed" not in s and "preempted" not in s


def test_a_sent_reach_out_with_a_reply_reads_as_such(tmp_path) -> None:
    run = _run(outcome_kind="reached_out_sent",
               reach_out={"wanted": True, "why": "w", "decision": "sent", "gate": None, "decided_at": NOW_MS,
                          "sent_at": NOW_MS, "composed_text": "Juniper, the repair step…",
                          "reply": {"at": NOW_MS + 60000, "text": "oh no, which step?"}},
               harness={"elapsed_sec": 712.4, "turn_correlation_id": "abc"})
    story = {"available": True, "found": True, "run": run, "readings_available": True, "journal_body": "",
             "timeline": [{"at": NOW_MS, "offset_sec": 3600.0, "kind": "outreach", "decision": "sent", "gate": None, "composed_text": "Juniper, the repair step…", "sent_at": NOW_MS},
                          {"at": NOW_MS + 60000, "offset_sec": 3660.0, "kind": "reply", "text": "oh no, which step?"}]}
    out = _render({"story": story}, tmp_path)
    s = out["story"]
    assert 'class="dec sent">sent' in s
    assert "Juniper replied</span>" in s and "next message in that session, within 12h" in s
    assert "oh no, which step?" in s
    assert "12 min in the harness" in s and ">abc<" in s
    assert "No supervisor readings" not in s


def test_a_not_recorded_decision_is_not_dressed_up_as_a_gate(tmp_path) -> None:
    run = _run(outcome_kind="reached_out_blocked",
               reach_out={"wanted": True, "why": "w", "decision": "not_recorded", "gate": None, "decided_at": None,
                          "sent_at": None, "composed_text": "", "reply": None})
    out = _render({"story": {"available": True, "found": True, "run": run, "readings_available": False, "journal_body": "", "timeline": []}}, tmp_path)
    assert "not recorded — nothing wrote a decision" in out["story"]
    assert "blocked:" not in out["story"]


# --- explicit reply box (design doc "Missing question 1, option (b)") ------


def test_the_reply_box_shows_only_for_a_confirmed_sent_outreach(tmp_path) -> None:
    sent_run = _run(outcome_kind="reached_out_sent",
                     reach_out={"wanted": True, "why": "w", "decision": "sent", "gate": None,
                                "decided_at": NOW_MS, "sent_at": NOW_MS, "composed_text": "hi Juniper",
                                "reply": None, "can_reply": True})
    story = {"available": True, "found": True, "run": sent_run, "readings_available": False,
             "journal_body": "", "timeline": []}
    out = _render({"story": story}, tmp_path)
    s = out["story"]
    assert 'class="reply-box"' in s
    assert f'data-reply-run="{sent_run["run_id"]}"' in s
    assert f'data-reply-send="{sent_run["run_id"]}"' in s
    assert 'class="reply-text"' in s and "Send reply" in s


def test_the_reply_box_is_absent_when_the_outreach_was_blocked(tmp_path) -> None:
    blocked_run = _run(outcome_kind="reached_out_blocked",
                        reach_out={"wanted": True, "why": "w", "decision": "blocked:daily_cap",
                                   "gate": "daily_cap", "decided_at": NOW_MS, "sent_at": None,
                                   "composed_text": "", "reply": None, "can_reply": False})
    story = {"available": True, "found": True, "run": blocked_run, "readings_available": False,
             "journal_body": "", "timeline": []}
    out = _render({"story": story}, tmp_path)
    assert "reply-box" not in out["story"]


def test_the_reply_box_is_absent_when_no_reach_out_was_wanted(tmp_path) -> None:
    run = _run()  # base fixture: reach_out.wanted is False
    story = {"available": True, "found": True, "run": run, "readings_available": False,
             "journal_body": "", "timeline": []}
    out = _render({"story": story}, tmp_path)
    assert "reply-box" not in out["story"]


def test_the_page_wires_the_reply_post_and_does_not_render_the_reply_optimistically() -> None:
    page = TEMPLATE.read_text(encoding="utf-8")
    assert "/curiosity/api/run/${encodeURIComponent(runId)}/reply" in page
    assert "data-reply-send" in page
    assert "async function sendReply" in page
    # The reply is only shown once the backend confirms and a later poll
    # picks up the real chat_history_log row -- never rendered as delivered
    # from the POST response itself.
    assert 'ta.value = ""' in page
    assert "openRun(runId)" in page


def test_story_shows_summary_prior_outcome_and_lived_answer(tmp_path) -> None:
    run = _run(hops=3, findings=1, revisions=0)
    story = {
        "available": True, "found": True, "run": run, "readings_available": False,
        "journal_body": "",
        "summary": {
            "hops": 3, "findings": 1, "revisions": 0, "helps": 1,
            "peer_briefs": [{"status": "ok", "peer": "claude"}],
            "role": {"choice": "hire_peer", "why": "needed an outside read"},
            "active_sec": 120.0, "lane_wait_sec": 30.0,
            "has_starting_prior": True, "verdict": "answered",
        },
        "prior_outcome": {
            "prior": {
                "prior_id": "self:outward_learning_in_record_not_in_loop_20260921",
                "claim": "outward learning lives in the record but not the loop",
                "status": "open", "confidence": 0.42,
            },
            "outcome_text": "The loop still does not ingest outward learning as a first-class hop.",
            "outcome_kind": "lived_answer",
            "verdict": "answered",
            "verdict_basis": "Wrote lived answer; peer brief ok",
        },
        "timeline": [
            {"at": None, "offset_sec": None, "kind": "starting_prior", "prior_id": "self:outward_learning_in_record_not_in_loop_20260921",
             "claim": "outward learning lives in the record but not the loop", "status": "open", "confidence": 0.42},
            {"at": NOW_MS, "offset_sec": 10.0, "kind": "self_write", "write_kind": "lived_answer",
             "text": "The loop still does not ingest outward learning as a first-class hop.",
             "evidence": "graph", "question_id": "q1"},
        ],
    }
    out = _render({"story": story}, tmp_path)
    s = out["story"]
    assert "Run snapshot" in s
    assert "<b>3</b> hops" in s and "<b>1</b> help requests" in s
    assert "peer: <b>ok/claude</b>" in s
    assert "Prior → outcome" in s
    assert "self:outward_learning_in_record_not_in_loop_20260921" in s
    assert "outward learning lives in the record but not the loop" in s
    assert "What it found" in s
    assert "The loop still does not ingest outward learning" in s
    assert 'class="verdict answered">answered' in s
    assert "Wrote lived answer" in s
    assert "starting prior" in s
    assert "wrote a lived answer" in s


def test_a_missing_run_and_an_unreadable_run_read_differently(tmp_path) -> None:
    missing = _render({"story": {"available": True, "found": False, "run_id": "nope"}}, tmp_path)
    broken = _render({"story": {"available": False, "reason": "ConnectionError: nope"}}, tmp_path)
    assert "No store knows run" in missing["story"]
    assert "Could not read this run: ConnectionError" in broken["story"]


def test_priors_hide_closed_by_default_and_the_toggle_and_filter_work(tmp_path) -> None:
    priors = [_prior(), _prior(prior_id="dead", claim="a refuted claim", status="refuted", is_closed=True, trajectory=[])]
    atlas = _atlas(priors=priors, live_total=1, closed_total=1)
    out = _render({"atlas": atlas}, tmp_path)
    assert "a live claim" in out["priors"] and "a refuted claim" not in out["priors"]
    assert "Show closed (1)" in out["toggle-closed"]
    assert "1 shown of 2 (1 live, 1 closed)" in out["priors-note"]
    assert "<svg" in out["priors"], "a recorded two-point history draws a time-axis sparkline"
    assert 'data-run="446ddd7165d5"' in out["priors"], "last tested by opens that run"

    shown = _render({"atlas": atlas, "show_closed": True}, tmp_path)
    assert "a refuted claim" in shown["priors"] and "Hide closed (1)" in shown["toggle-closed"]
    filtered = _render({"atlas": atlas, "show_closed": True, "filter": "refuted"}, tmp_path)
    assert "a refuted claim" in filtered["priors"] and "a live claim" not in filtered["priors"]


def test_an_unrecorded_trajectory_says_not_recorded_not_never_moved(tmp_path) -> None:
    prior = _prior(trajectory=[{"run_id": "r1", "confidence": 0.85, "status": "open", "recorded": False, "written_at": None}])
    out = _render({"atlas": _atlas(priors=[prior], history_recorded=False)}, tmp_path)
    assert "no revision recorded yet" in out["priors"]


def test_the_self_card_and_briefs_render_and_prose_is_escaped(tmp_path) -> None:
    atlas = _atlas(peer_briefs=[{"brief_id": "b", "help_id": "h", "run_id": "r9", "peer": "claude",
                                 "status": "refused_budget", "summary": "", "refusal_reason": "no budget"}])
    atlas["self"]["current"]["content"] = '<img src=x onerror="alert(1)"> & more'
    out = _render({"atlas": atlas}, tmp_path)
    assert "&lt;img" in out["self-current"] and "<img" not in out["self-current"]
    assert "&amp; more" in out["self-current"]
    assert "Contractor briefs (1)" in out["briefs-summary"]
    assert "refused: no budget" in out["peer-briefs-table"]


# --- nothing Orion wrote is cut off ------------------------------------------


_LONG = "Orion kept going past where the old page stopped reading. " * 20  # ~1180 chars
_TAIL = "the last sentence Juniper could never see."


def test_story_prose_renders_whole_not_clipped(tmp_path) -> None:
    long_text = _LONG + _TAIL
    run = _run()
    story = {
        "available": True, "found": True, "run": run, "readings_available": False, "journal_body": "",
        "summary": {"hops": 1, "role": {"choice": "hire_peer", "why": long_text}},
        "timeline": [
            {"at": NOW_MS, "offset_sec": 1.0, "kind": "finding", "text": "f", "evidence": long_text},
            {"at": NOW_MS, "offset_sec": 2.0, "kind": "self_write", "write_kind": "lived_answer",
             "text": "t", "evidence": long_text},
            {"at": NOW_MS, "offset_sec": 3.0, "kind": "revision", "prior_id": "p1", "claim": long_text,
             "from": 0.5, "to": 0.6, "from_status": "open", "to_status": "revised"},
            {"at": NOW_MS, "offset_sec": 4.0, "kind": "self_sense_answer", "question_key": "q",
             "answer_text": long_text, "answer_source": "llm"},
        ],
    }
    s = _render({"story": story}, tmp_path)["story"]
    assert s.count(_TAIL) == 5, "role why, two evidences, revision claim, self-sense answer"
    assert "…" not in s


def test_an_unscored_self_sense_answer_says_why_and_shows_no_dash(tmp_path) -> None:
    """Orion's review of PR #5692, round 3: a blank score with no reason reads as a bug or as a zero."""
    item = {"at": NOW_MS, "offset_sec": 1.0, "kind": "self_sense_answer", "question_key": "q", "answer_text": "a",
            "answer_source": "http", "self_label_score": None, "grounded_record_score": None}
    run = {**_run(), "line": "self_sense_eval", "self_sense": {
        "questions_answered": 4, "questions_scored": 3, "questions_recorded": 4, "questions_expected": 4}}
    story = {"available": True, "found": True, "run": run, "readings_available": False, "journal_body": "",
             "summary": {}, "timeline": [
                 {**item, "not_scored": "self_definition_status=read_failed(<b>unreachable</b>)"},
                 {**item, "self_label_score": 0, "grounded_record_score": 4, "not_scored": ""}]}
    s = _render({"story": story}, tmp_path)["story"]
    assert "not scored: self_definition_status=read_failed(&lt;b&gt;unreachable&lt;/b&gt;) · http" in s
    assert s.count("self-label") == 1 and "self-label 0 · grounded 4 · http" in s
    assert "3 of 4 questions scored" in s, "an answered question with no measured score is not a scored one"
    run["self_sense"]["questions_expected"] = None
    s = _render({"story": story}, tmp_path)["story"]
    assert "3 questions scored (how many were asked is unknown)" in s and "of null" not in s


def test_contractor_brief_summaries_render_whole(tmp_path) -> None:
    atlas = _atlas(peer_briefs=[
        {"brief_id": "a", "help_id": "h", "run_id": "r1", "peer": "claude", "status": "ok",
         "summary": _LONG + _TAIL, "refusal_reason": None},
        {"brief_id": "b", "help_id": "h", "run_id": "r2", "peer": "claude", "status": "refused_budget",
         "summary": "", "refusal_reason": _LONG + _TAIL},
    ])
    table = _render({"atlas": atlas}, tmp_path)["peer-briefs-table"]
    assert table.count(_TAIL) == 2 and "…" not in table


def test_a_long_prior_claim_is_all_there_and_opens_on_click(tmp_path) -> None:
    long_claim = _LONG + _TAIL
    atlas = _atlas(priors=[_prior(), _prior(prior_id="long", claim=long_claim)])
    closed = _render({"atlas": atlas}, tmp_path)["priors"]
    assert _TAIL in closed, "the full claim is in the DOM; only CSS clamps it"
    assert 'data-prior-claim="long"' in closed and "read it all" in closed
    assert closed.count("claim-toggle") == 1, "a short claim gets no toggle"
    assert "is-open" not in closed

    # A poll that brings a changed payload re-renders the cards; the open one stays open.
    polled = _atlas(priors=[_prior(), _prior(prior_id="long", claim=long_claim, times_tested=3)])
    opened, reclosed, reopened, after_poll = _render(
        {"atlas": atlas, "toggles": ["long", "long", "long"], "atlas_changed": polled}, tmp_path
    )["toggled"]
    assert opened.count("is-open") == 1 and "show less" in opened and 'aria-expanded="true"' in opened
    assert "is-open" not in reclosed and "read it all" in reclosed
    assert "is-open" in reopened
    assert "tested 3×" in after_poll and after_poll.count("is-open") == 1

    page = TEMPLATE.read_text(encoding="utf-8")
    assert ".prior .claim.is-open" in page and "-webkit-line-clamp: unset" in page
    assert 'closest("[data-prior-claim]")' in page and "togglePriorClaim(claim.getAttribute" in page


def test_orion_prose_in_the_story_is_escaped(tmp_path) -> None:
    run = _run()
    story = {"available": True, "found": True, "run": run, "readings_available": False, "journal_body": "",
             "timeline": [{"at": NOW_MS, "offset_sec": 1.0, "kind": "hop", "attempt": 1, "n": 1,
                           "note": '<img src=x onerror="alert(1)"> a & b < c', "readings": []}]}
    out = _render({"story": story}, tmp_path)
    assert "<img" not in out["story"] and "&lt;img" in out["story"] and "a &amp; b &lt; c" in out["story"]


# --- urgent runs (Plan 3 Task 7) -------------------------------------------


def test_the_page_has_the_run_urgent_box_and_posts_json() -> None:
    page = TEMPLATE.read_text(encoding="utf-8")
    assert '<textarea id="urgent-question"' in page
    assert 'maxlength="2000"' in page.split('<textarea id="urgent-question"', 1)[1].split(">", 1)[0]
    assert 'id="urgent-run"' in page and "Run urgent" in page
    assert 'fetch("/curiosity/api/urgent"' in page
    block = page.split('fetch("/curiosity/api/urgent"', 1)[1][:400]
    assert '"Content-Type": "application/json"' in block
    assert "JSON.stringify({ question" in block
    assert 'id="urgent-list"' in page
    assert "incident ${" in page and "started" in page
    assert "Refused: ${" in page


def test_the_urgent_list_is_refreshed_on_load() -> None:
    page = TEMPLATE.read_text(encoding="utf-8")
    body = page.split("async function load(", 1)[1].split("\n}\n", 1)[0]
    assert "loadUrgent(" in body
    assert "/curiosity/api/urgent" in page.split("async function loadUrgent", 1)[1][:300]


def test_urgent_list_renders_newest_first_escaped_and_links_the_run(tmp_path) -> None:
    urgent = {"available": True, "incidents": [
        {"incident_id": "b" * 32, "run_id": "abc123", "question": '<img src=x onerror="alert(1)"> hot?',
         "trigger": "manual", "subject": "", "requested_at": "2026-09-28T21:30:00+00:00",
         "requested_by": "juniper", "status": "reported_final"},
        {"incident_id": "a" * 32, "run_id": None, "question": "second",
         "trigger": "heat", "subject": "circe/gpu2", "requested_at": "2026-09-28T20:00:00+00:00",
         "requested_by": "hardware-watch", "status": "dispatch_failed"},
    ]}
    out = _render({"urgent": urgent}, tmp_path)
    s = out["urgent-list"]
    assert "<img" not in s and "&lt;img" in s
    assert s.index("hot?") < s.index("second")
    assert 'data-run="abc123"' in s
    assert s.count("data-run=") == 1, "no run id, no link"
    assert "reported_final" in s and "dispatch_failed" in s
    assert "manual" in s and "heat" in s and "circe/gpu2" in s


def test_urgent_list_empty_and_unreadable_read_differently(tmp_path) -> None:
    empty = _render({"urgent": {"available": True, "incidents": []}}, tmp_path)
    broken = _render({"urgent": {"available": False, "reason": "RuntimeError: <redis> down", "incidents": []}}, tmp_path)
    assert "No urgent runs yet" in empty["urgent-list"]
    assert "could not be read" in broken["urgent-list"]
    assert "&lt;redis&gt;" in broken["urgent-list"] and "<redis>" not in broken["urgent-list"]


def test_an_unreadable_store_and_an_unconfigured_graph_read_differently(tmp_path) -> None:
    broken = _render({"runs": _runs(available=False, reason="RuntimeError: pg down", runs=[])}, tmp_path)
    assert "Sittings could not be read" in broken["banners"]
    partial = _render({"runs": _runs(stores={"postgres": "ok", "graph": "ConnectionError: nope"})}, tmp_path)
    assert "graph read failed" in partial["banners"] and "partial" in partial["banners"]
    off = _render({"runs": _runs(stores={"postgres": "ok", "graph": "graph_not_configured"})}, tmp_path)
    assert "switched off" in off["banners"] and "failed" not in off["banners"]


# --- the Hub tab -----------------------------------------------------------
#
# CLAUDE.md section 9: a rendered template, a linked asset, and the changed
# interaction are three separate things and all three have to be checked.


def test_the_tab_button_and_its_panel_both_exist() -> None:
    index = (_HUB / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="curiosityAtlasTabButton"' in index
    assert 'href="#curiosity-atlas"' in index
    assert 'id="curiosity-atlas" data-panel="curiosity-atlas"' in index
    assert 'src="/curiosity"' in index, "the iframe must point at the real route"


def test_the_iframe_is_sized_to_the_viewport_not_its_minimum() -> None:
    """`h-full` never resolved (its flex parent has no definite height), so
    the frame sat at its 40rem floor on every screen."""
    index = (_HUB / "templates" / "index.html").read_text(encoding="utf-8")
    frame = index.split('id="curiosityAtlasPanelFrame"', 1)[1].split(">", 1)[0]
    assert "h-[calc(100vh-" in frame and "h-full" not in frame


def test_every_hub_side_wire_the_tab_needs_is_present() -> None:
    app = (_HUB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    for needle in (
        'document.getElementById("curiosityAtlasTabButton")',
        'document.getElementById("curiosity-atlas")',
        'document.getElementById("curiosityAtlasPanelFrame")',
        'document.getElementById("curiosityAtlasPanelRefresh")',
        'effectiveTab === "curiosity-atlas"',
        'setActiveTab("curiosity-atlas")',
        'h === "#curiosity-atlas"',
        "styleTabButton(curiosityAtlasTabButton, isCuriosityAtlas)",
    ):
        assert needle in app, needle


def test_the_page_stops_polling_when_its_panel_is_hidden() -> None:
    """The iframe keeps running behind a hidden tab. Without this contract the
    page is a FalkorDB read every 60s for a panel nobody is looking at."""
    page = TEMPLATE.read_text(encoding="utf-8")
    assert "window.OrionCuriosityAtlas" in page
    for fn in ("refresh", "activate", "deactivate"):
        assert fn in page, fn
    assert "clearInterval" in page, "deactivate must actually stop the timer"
    assert "visibilitychange" in page

    app = (_HUB / "static" / "js" / "app.js").read_text(encoding="utf-8")
    assert "OrionCuriosityAtlas" in app, "the host never calls the contract"
    assert 'ping("deactivate")' in app, "hiding the tab must call deactivate"


def test_the_standalone_link_and_the_iframe_agree_on_the_route() -> None:
    index = (_HUB / "templates" / "index.html").read_text(encoding="utf-8")
    block = index.split('id="curiosity-atlas"', 1)[1].split("</section>", 1)[0]
    assert block.count('"/curiosity"') == 2, block.count('"/curiosity"')


# --- the queued curiosity focus (orion/curiosity/focus.py) --------------------


def _focus(**over) -> dict:
    base = {"focus_id": "0f0c0c05-0000-4000-8000-000000000001", "question": "How much of the bus is <heartbeats>?",
            "why": "I keep guessing", "origin": "self", "status": "pending",
            "queued_at": "2026-10-16T15:00:00+00:00", "expires_at": "2026-10-18T15:00:00+00:00",
            "taken_by_run": None, "disposition": None, "disposition_words": "unknown (the run recorded none)",
            "story": "queued"}
    base.update(over)
    return base


def test_the_pending_focus_shows_with_a_clear_button_and_is_escaped(tmp_path) -> None:
    runs = _runs()
    runs["schedule"]["pending_focus"] = {"available": True, "enabled": True, "focus": _focus()}
    card = _render({"runs": runs}, tmp_path)["focus-pending"]
    assert "How much of the bus is &lt;heartbeats&gt;?" in card and "<heartbeats>" not in card
    assert "Orion chose this" in card and "I keep guessing" in card
    assert 'data-focus-clear="0f0c0c05-0000-4000-8000-000000000001"' in card


def test_juniper_origin_nothing_queued_and_unreadable_read_differently(tmp_path) -> None:
    runs = _runs()
    runs["schedule"]["pending_focus"] = {"available": True, "enabled": True, "focus": _focus(origin="juniper")}
    card = _render({"runs": runs}, tmp_path)["focus-pending"]
    assert "Orion marked this as coming from you" in card and "you asked for this" not in card
    runs["schedule"]["pending_focus"] = {"available": True, "enabled": False, "focus": None}
    empty = _render({"runs": runs}, tmp_path)["focus-pending"]
    assert "Nothing queued" in empty and "switched off" in empty and "data-focus-clear" not in empty
    runs["schedule"]["pending_focus"] = {"available": False, "enabled": True, "focus": None}
    assert "could not be read" in _render({"runs": runs}, tmp_path)["focus-pending"]


def test_a_run_that_took_a_focus_says_so_in_its_chip(tmp_path) -> None:
    runs = _runs(runs=[_run(focus=_focus(status="ran", disposition_words="set aside: no material"))])
    strip = _render({"runs": runs}, tmp_path)["strip"]
    assert "took a queued focus: set aside: no material" in strip
    assert "took a queued focus" not in _render({"runs": _runs()}, tmp_path)["strip"]
    failed = _runs(runs=[_run(focus=_focus(status="failed"))])
    strip = _render({"runs": failed}, tmp_path)["strip"]
    assert "took a queued focus; the run failed" in strip and "unknown" not in strip
    taken = _runs(runs=[_run(focus=_focus(status="taken"))])
    assert "end is not recorded yet" in _render({"runs": taken}, tmp_path)["strip"]


def test_the_clear_button_sends_delete_to_the_focus_route() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    assert '/curiosity/api/focus/${encodeURIComponent(focusId)}`, { method: "DELETE" }' in html
    assert 'closest("[data-focus-clear]")' in html and "clearFocus(" in html
