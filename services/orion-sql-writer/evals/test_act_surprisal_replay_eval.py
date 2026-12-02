"""The act surprisal replay counts what Prime hunger's ln 10 bar would see (shared bet primitives Patch B)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import act_surprisal_replay as replay  # noqa: E402


def test_fixture_counts_misses_hits_and_own_thought_apart():
    out = replay.summarize(replay.FIXTURE)
    assert out["graded"] == 4
    # retro_watch missed at 0.95 (-ln 0.05 = 3.0), prime.predict hit at 0.12 (2.1), prime.infer missed at 0.97 (3.5).
    assert out["over_ln10"]["misses"] == 1 and out["over_ln10"]["hits"] == 0 and out["over_ln10"]["own_thought"] == 1
    assert out["over_ln2"]["n"] == 3 and out["over_ln2"]["families"] == 3
    assert out["families"]["hub.retro_watch.look"]["mean_s"] == round(-math.log(0.05), 4)


def test_an_expired_close_never_passes_a_bar():
    # The clock closed it at the horizon with no report: close_act keeps the KL, so the bar never sees it
    # (Orion's review of #4103, question 6). It still counts in its family's calibration.
    rows = [{"actor": "hub.retro_watch", "verb": "look", "predicted": 0.99, "value": 0, "kl": 0.01,
             "source": "expired"}]
    out = replay.summarize(rows)
    assert out["expired_kept_kl"] == 1 and out["over_ln10"]["misses"] == 0 and out["over_ln2"]["n"] == 0
    assert out["families"]["hub.retro_watch.look"]["n"] == 1
    # An expired output_used close is the resolver's own observation (made, nobody used it): it stays surprisal.
    used = [{"actor": "thought.painting", "verb": "make", "predicted": 0.99, "value": 0, "kl": 0.01,
             "source": "expired", "signal": "output_used"}]
    assert replay.summarize(used)["over_ln10"]["misses"] == 1


def test_a_confident_unlikely_hit_passes_the_bar():
    rows = [{"actor": "prime", "verb": "predict", "predicted": 0.05, "value": 1, "kl": None}]
    assert replay.summarize(rows)["over_ln10"]["hits"] == 1


def test_all_hit_family_at_its_stated_p_is_not_read_as_miscalibrated():
    # 40 hits at p = 0.98: excess is a constant -0.08, but under calibration a 0.98 bet misses 1 in 50, so 40 hits
    # is ordinary. The calm SE (not the sample SE, which is 0 here) must say so.
    rows = [{"actor": "d", "verb": "ask", "predicted": 0.98, "value": 1, "kl": 0.0} for _ in range(40)]
    assert replay.summarize(rows)["families"]["d.ask"]["reads"] == "calibrated"


def test_calibrated_family_reads_calibrated():
    # 40 bets at p = 0.5, half hit: excess is exactly 0.
    rows = [{"actor": "a", "verb": "make", "predicted": 0.5, "value": i % 2, "kl": 0.1} for i in range(40)]
    fam = replay.summarize(rows)["families"]["a.make"]
    assert fam["mean_excess"] == 0.0 and fam["reads"] == "calibrated"


def test_a_close_that_could_not_run_never_passes_a_bar():
    # #4125: the act never got to run. The close event says so (ran False), or for an older row the producer's own
    # note shape says what it would send today. Either way close_act keeps the KL, so no bar sees it.
    rows = [
        {"actor": "thought.painting", "verb": "make", "predicted": 0.99, "value": 0, "source": "producer", "ran": False},
        {"actor": "hub.retro_watch", "verb": "look", "predicted": 0.95, "value": 0, "source": "producer",
         "note": "look no_seat: pool:deadline"},
        {"actor": "durable.session_roundup", "verb": "ask", "predicted": 0.97, "value": 0, "source": "producer",
         "note": "failed: retry_skipped_insufficient_time: RpcPublishedToNobody: no listener"},
        {"actor": "durable.pr_field_note", "verb": "make", "predicted": 0.99, "value": 0, "source": "producer",
         "note": "cancelled"},
        {"actor": "durable.session_roundup", "verb": "ask", "predicted": 0.97, "value": 0, "source": "producer",
         "note": "failed: HarnessStepFailed: harness_step_failed:turn:rpc:RpcNoListener"},
    ]
    out = replay.summarize(rows)
    assert out["not_run_kept_kl"]["n"] == 5 and out["over_ln10"]["misses"] == 0 and out["over_ln2"]["n"] == 0


def test_a_failure_the_producer_does_not_call_not_run_stays_a_miss():
    rows = [{"actor": "durable.session_roundup", "verb": "ask", "predicted": 0.97, "value": 0, "source": "producer",
             "note": "failed: deterministic: ValueError: bad brief"},
            {"actor": "hub.retro_watch", "verb": "look", "predicted": 0.95, "value": 0, "source": "producer",
             "note": "look failed: no_frames:1"},
            # The turn ran 39 steps and was cut short: a real miss, not "could not run".
            {"actor": "durable.pr_field_note", "verb": "make", "predicted": 0.99, "value": 0, "source": "producer",
             "note": "failed: HarnessStepFailed: field_note_no_receipt:#4066:'[Cut short - not a finished answer.]'"},
            {"actor": "durable.session_roundup", "verb": "ask", "predicted": 0.97, "value": 0, "source": "producer",
             "note": "failed: retry_skipped_insufficient_time: ValueError: bad output"},
            # Old deadline rows carry no attempt count, so the replay cannot say.
            {"actor": "durable.session_roundup", "verb": "ask", "predicted": 0.97, "value": 0, "source": "producer",
             "note": "failed: workflow_deadline"}]
    out = replay.summarize(rows)
    assert out["not_run_kept_kl"]["n"] == 0 and out["over_ln10"]["misses"] == 5
