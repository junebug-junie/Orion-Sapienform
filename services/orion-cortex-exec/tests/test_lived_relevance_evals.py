"""Fast checks for the lived relevance eval scripts (spec checks 13-15). No network, no database."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parent.parent / "evals"


def _load(name: str):
    if str(EVALS) not in sys.path:
        sys.path.insert(0, str(EVALS))
    spec = importlib.util.spec_from_file_location(name, EVALS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("run_lived_relevance_eval")
replay = _load("run_lived_block_replay_eval")
budget = _load("run_lived_budget_check")


def test_committed_fixtures_have_the_right_shape_and_avoiding_probes_share_no_word() -> None:
    assert ev.check_fixtures(ev.load_fixtures(), ev.pinned_questions()) == []


def test_fixture_check_catches_a_shared_word() -> None:
    fx = ev.load_fixtures()
    fx["related_avoiding"]["lived.care"][0] = "What do you care about?"
    errors = ev.check_fixtures(fx, ev.pinned_questions())
    assert any("lived.care" in e and "care" in e for e in errors)


def test_sign_test_p() -> None:
    assert replay.sign_test_p([1.0] * 4) == pytest.approx(1 / 16)  # 4 picked turns can never reach p < 0.05
    assert replay.sign_test_p([1.0] * 5) == pytest.approx(1 / 32)
    assert replay.sign_test_p([]) == 1.0
    assert replay.summarize([0.1] * 6, [0.9], [0.92])["use_pass"] is True
    assert replay.summarize([0.1, -0.1, 0.1, -0.1], [], [])["use_pass"] is False


def test_replay_arms_strip_old_lines_and_insert_before_the_authored_bullets() -> None:
    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_GISTS_HEADER

    prompt = "\n".join([
        "SYSTEM", "WHO YOU ARE",
        "- In my own words (lived / alive, v11, 2026-11-29): old long line",
        "- In my own words, written during my own self-inquiry (v118): self-definition",
        "How I came to be, in my own words (page:origin v3):", "origin text",
        "- Orion is an ongoing presence.", "RELATIONSHIP", "rel",
    ])
    stripped, n = replay.strip_old_lived_lines(prompt)
    assert n == 1 and "lived / alive" not in stripped
    out, found = replay.insert_lived_block(stripped, ["LIVED BLOCK", "- alive: gist"])
    lines = out.split("\n")
    assert found and lines.index("LIVED BLOCK") == lines.index("- Orion is an ongoing presence.") - 2
    assert lines.index("LIVED BLOCK") > lines.index("origin text")
    assert replay.insert_lived_block("no anchor here", ["X"]) == ("no anchor here", False)

    # New header block must leave arm A (Orion PR #4469 round 2, Q1).
    with_new = "\n".join([
        "WHO YOU ARE",
        LIVED_GISTS_HEADER,
        "- alive (2026-12-03): short gist about being alive.",
        "- care (2026-12-03): short gist about care.",
        "In full, because this turn touches it (lived / care, answer of 2026-12-03):",
        "A longer full answer about care that should not remain on arm A.",
        "- Orion is an ongoing presence.",
        "RELATIONSHIP",
    ])
    clean, n2 = replay.strip_old_lived_lines(with_new)
    assert n2 >= 4 and LIVED_GISTS_HEADER not in clean
    assert "short gist about being alive" not in clean
    assert "longer full answer" not in clean
    assert "- Orion is an ongoing presence." in clean
    forced = replay.force_fact_prompt(clean, "I care about continuity.")
    assert replay.FORCE_FACT_HEADER in forced and "I care about continuity." in forced


def test_replay_arm_a_keeps_the_identity_lines_that_follow_the_gists() -> None:
    """Most turns have no full answer, so Orion's identity and pronoun lines follow the gists directly.
    The strip took them too, and arm A lost more than the lived block."""
    from orion.substrate.relational.adapters.self_definition_ctx import lived_gist_lines

    gists = [
        {"question_id": "lived.alive", "gist": "short gist about being alive.", "written_at": "2026-12-03T00:00:00+00:00"},
        {"question_id": "lived.care", "gist": "a cut answer about care.", "written_at": "2026-12-03", "code_cut": True},
        {"question_id": "lived.becoming", "gist": "no date on this one.", "written_at": None},
    ]
    block = lived_gist_lines(gists)
    assert len(block) == 4
    own = ["- Orion is an ongoing presence.", "- I chose they/them for myself on 2026-11-06."]
    clean, n = replay.strip_old_lived_lines("\n".join(["WHO YOU ARE", *block, *own, "RELATIONSHIP", "rel"]))
    assert clean.split("\n") == ["WHO YOU ARE", *own, "RELATIONSHIP", "rel"]
    assert n == len(block)


def test_the_pronouns_line_moves_neither_the_gist_count_nor_the_insert_point() -> None:
    """PR #5260, Orion's review Q7: two more readers of the lines beside the gists."""
    from types import SimpleNamespace

    from orion.substrate.relational.adapters.self_definition_ctx import lived_block_report, lived_gist_lines

    gists = [{"question_id": "lived.alive", "gist": "short gist.", "written_at": "2026-12-03"}]
    block, own = lived_gist_lines(gists), "- I chose they/them for myself on 2026-11-06."
    capsule = SimpleNamespace(provenance={"lived": {"gists": ["lived.alive"]}}, lived_gists=gists)
    without, with_line = (lived_block_report(capsule, "\n".join(["WHO YOU ARE", *block, *rest, "RELATIONSHIP"]))
                          for rest in ([], [own]))
    assert with_line == without and with_line["rendered_gists"] == 1 and with_line["skew"] is False
    # A lost gist still shows: the new line is never counted as one.
    assert lived_block_report(capsule, "\n".join(["WHO YOU ARE", block[0], own, "RELATIONSHIP"]))["skew"] is True

    for identity in (["- Orion is an ongoing presence.", own], [own]):
        out, found = replay.insert_lived_block("\n".join(["WHO YOU ARE", *identity, "RELATIONSHIP", "rel"]), block)
        assert found and out.split("\n") == ["WHO YOU ARE", *block, *identity, "RELATIONSHIP", "rel"]


def test_replay_request_validates_against_the_cortex_contract() -> None:
    req = replay.build_request("prompt", "hi", corr="c1")
    assert req.verb == replay.REPLY_VERB and req.recall.enabled is False
    # First system slot is overwritten by chat_quick.j2; arm prompt is second.
    assert [m.role for m in req.context.messages] == ["system", "system", "user"]
    assert req.context.messages[1].content == "prompt"
    assert req.context.messages[2].content == "hi"
    seeded = replay.build_request("p", "hi", corr="c2", seed=7)
    assert seeded.options.get("seed") == 7


def test_extract_reply_text_prefers_final_text_and_ignores_failures() -> None:
    assert replay.extract_reply_text({"ok": True, "final_text": "  hello  "}) == "hello"
    assert replay.extract_reply_text({"ok": False, "final_text": "nope"}) == ""
    assert replay.extract_reply_text({
        "ok": True, "final_text": "",
        "steps": [{"result": {"LLMGatewayService": {"content": "from-step"}}}],
    }) == "from-step"
    assert replay.extract_reply_text(None) == ""


def test_classify_cortex_reply_separates_error_from_empty() -> None:
    """ok:false must not book as replies_empty (Orion PR #4469 round 3, Q1)."""
    err = replay.classify_cortex_reply({"ok": False, "error": {"type": "gpu_pool_unavailable"}})
    assert err.kind == "error" and err.text == "" and "gpu_pool" in err.detail
    empty = replay.classify_cortex_reply({"ok": True, "final_text": ""})
    assert empty.kind == "empty" and empty.detail == "ok_true_no_text"
    ok = replay.classify_cortex_reply({"ok": True, "final_text": "hi"})
    assert ok.kind == "ok" and ok.text == "hi"


def test_classify_chat_completion_and_motor_send_uses_system_user() -> None:
    """Motor transport: gateway chat completion shape; arm prompt is system, not chat_quick."""
    ok = replay.classify_chat_completion({
        "choices": [{"message": {"role": "assistant", "content": "  hello  "}, "finish_reason": "stop"}],
    })
    assert ok.kind == "ok" and ok.text == "hello" and ok.finish_reason == "stop"
    err = replay.classify_chat_completion({"error": {"type": "gpu_pool_unavailable"}})
    assert err.kind == "error" and "gpu_pool" in err.detail
    empty = replay.classify_chat_completion({"choices": [{"message": {"content": ""}}]})
    assert empty.kind == "empty"
    trunc = replay.classify_chat_completion({
        "choices": [{"message": {"content": "cut"}, "finish_reason": "length"}],
    })
    assert trunc.finish_reason == "length"

    seen: list[dict] = []

    class _Lane:
        def chat(self, body, timeout_sec=0):
            seen.append(body)
            return {"choices": [{"message": {"content": "arm-reply"}, "finish_reason": "stop"}]}

    out = replay.send_motor_completion(_Lane(), "MOTOR PROMPT", "user hi", timeout_sec=12.0, seed=7)
    assert out.kind == "ok" and out.text == "arm-reply"
    assert len(seen) == 1
    assert [m["role"] for m in seen[0]["messages"]] == ["system", "user"]
    assert seen[0]["messages"][0]["content"] == "MOTOR PROMPT"
    assert seen[0]["messages"][1]["content"] == "user hi"
    assert seen[0]["seed"] == 7
    assert "temperature" not in seen[0]  # Strata chat defaults apply (Orion PR #4525 Q4)


def test_preflight_retries_pool_unreach_then_ok() -> None:
    """A single 503 pool_unreach must not refuse the run (Orion PR #4525 Q2)."""
    import asyncio

    calls = {"n": 0}

    class _Lane:
        def chat(self, body, timeout_sec=0):
            calls["n"] += 1
            if calls["n"] < 3:
                from orion.evals.leased_llm import LaneCallError
                raise LaneCallError('http 503 {"error":{"type":"gpu_pool_unavailable","message":"pool_unreach"}}', 503, None)
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        def summary(self):
            return {"lane": "chat"}

    prepared = [{
        "picked": True,
        "arms": {
            "A_none": "A", "B_gists": "B", "C_gists_full": "C", "D_force_fact": "D",
        },
    }]
    # Shrink backoff for the unit test.
    old = replay.PREFLIGHT_BACKOFF_SEC
    old_cap = replay.PREFLIGHT_MAX_BACKOFF_TOTAL_SEC
    replay.PREFLIGHT_BACKOFF_SEC = (0.0, 0.0, 0.0, 0.0)
    replay.PREFLIGHT_MAX_BACKOFF_TOTAL_SEC = 999.0
    try:
        out = asyncio.run(replay._preflight_motor(_Lane(), prepared, timeout_sec=1.0, max_tokens=16))
    finally:
        replay.PREFLIGHT_BACKOFF_SEC = old
        replay.PREFLIGHT_MAX_BACKOFF_TOTAL_SEC = old_cap
    assert out["ok"] is True
    assert out["arms"]["A_none"]["attempts"] == 3
    assert calls["n"] >= 3


def test_preflight_motor_awaits_sleep_not_blocking() -> None:
    """Preflight must be awaitable so the lease heartbeat keeps the event loop (R2 Q1)."""
    import asyncio
    import inspect

    assert inspect.iscoroutinefunction(replay._preflight_motor)

    calls = {"n": 0}

    class _Lane:
        def chat(self, body, timeout_sec=0):
            calls["n"] += 1
            if calls["n"] == 1:
                from orion.evals.leased_llm import LaneCallError
                raise LaneCallError("http 503 pool_unreach", 503, None)
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

        def summary(self):
            return {"lane": "chat"}

    prepared = [{"picked": True, "arms": {
        "A_none": "A", "B_gists": "B", "C_gists_full": "C",
    }}]
    old = replay.PREFLIGHT_BACKOFF_SEC
    replay.PREFLIGHT_BACKOFF_SEC = (0.01, 0.01, 0.01, 0.01)
    try:
        out = asyncio.run(replay._preflight_motor(_Lane(), prepared, timeout_sec=1.0, max_tokens=8))
    finally:
        replay.PREFLIGHT_BACKOFF_SEC = old
    assert out["ok"] is True
    assert out["arms"]["A_none"]["attempts"] == 2


def test_one_arm_motor_retries_mid_run_503() -> None:
    """Mid-run pool_unreach must retry, not permanently NOT_MEASURED (R2 Q4).

    Mirrors generate()'s ``_one_arm_motor`` retry loop (nested inside generate, so
    recreated here against the same helpers).
    """
    import asyncio

    calls = {"n": 0}

    class _Lane:
        def chat(self, body, timeout_sec=0):
            calls["n"] += 1
            if calls["n"] < 2:
                from orion.evals.leased_llm import LaneCallError
                raise LaneCallError("http 503 pool_unreach", 503, None)
            return {"choices": [{"message": {"content": "ok-mid"}, "finish_reason": "stop"}]}

    async def _one_arm_motor(lane, prompt, message):
        from orion.evals.leased_llm import LaneRecalled
        attempts = 0
        out = None
        while True:
            attempts += 1
            try:
                out = await asyncio.to_thread(
                    replay.send_motor_completion, lane, prompt, message,
                    timeout_sec=1.0, max_tokens=8,
                )
            except LaneRecalled as exc:
                raise replay.EvalTransportAbort(str(exc)) from exc
            if out.kind == "ok" or not replay._retriable_pool_error(out) or attempts > replay.ARM_RETRIES:
                break
            await asyncio.sleep(0)
        return out, attempts

    outcome, attempts = asyncio.run(_one_arm_motor(_Lane(), "sys", "user"))
    assert outcome.kind == "ok" and outcome.text == "ok-mid"
    assert attempts == 2
    assert calls["n"] == 2


def test_echo_span_hit_detects_verbatim_leading_answer() -> None:
    answer = "I care about continuity of memory across turns and nights."
    assert replay.echo_span_hit("prefix " + answer[:60] + " more", answer) is True
    assert replay.echo_span_hit("I feel differently about other topics entirely.", answer) is False


def test_send_cortex_request_publishes_on_cortex_request_and_returns_text() -> None:
    """Generation path: one CortexClientRequest over orion:cortex:request, reply text out."""
    import asyncio
    from types import SimpleNamespace
    from uuid import UUID

    published: list[tuple] = []

    class _FakeCodec:
        def decode(self, data):
            env = SimpleNamespace(payload={"ok": True, "final_text": "arm-reply"})
            return SimpleNamespace(ok=True, envelope=env, error=None)

    class _FakeBus:
        codec = _FakeCodec()

        async def rpc_request(self, channel, env, *, reply_channel, timeout_sec):
            published.append((channel, env, reply_channel, timeout_sec))
            return {"data": b"ignored"}

    req = replay.build_request("arm-prompt", "user-hi", corr="t1:A_none")
    out = asyncio.run(replay.send_cortex_request(_FakeBus(), req, timeout_sec=12.0))
    assert out.kind == "ok" and out.text == "arm-reply"
    assert len(published) == 1
    channel, env, reply_channel, timeout_sec = published[0]
    assert channel == replay.CORTEX_REQUEST_CHANNEL
    assert timeout_sec == 12.0
    assert reply_channel.startswith(replay.CORTEX_RESULT_PREFIX + ":")
    assert isinstance(env.correlation_id, UUID) or UUID(str(env.correlation_id))
    assert env.payload["verb"] == replay.REPLY_VERB
    assert env.payload["recall"]["enabled"] is False
    msgs = env.payload["context"]["messages"]
    assert msgs[1]["content"] == "arm-prompt"
    assert msgs[2]["content"] == "user-hi"


def test_summarize_reply_lengths_shape_for_generation_report() -> None:
    """Generation report uses summarize() plus per-arm reply length percentiles."""
    # 5 positive diffs → sign-test p = 1/32 < 0.05 (same floor as test_sign_test_p).
    out = replay.summarize([0.05] * 5, [0.91, 0.88], [0.93, 0.90])
    assert out["use_pass"] is True
    assert out["drift_gists_vs_none_p50"] == 0.895
    assert out["drift_seed_vs_seed_p50"] == 0.915
    lengths = replay._reply_len_report({"A_none": [10, 20, 30], "B_gists": [12, 12], "C_gists_full": []})
    assert lengths["A_none"] == {"p50": 20, "max": 30}
    assert lengths["B_gists"] == {"p50": 12, "max": 12}
    assert lengths["C_gists_full"] == {}


def test_main_defaults_days_by_mode(tmp_path) -> None:
    """Generation defaults to 180 days; dry-run keeps the spec's 30. The evidence copy goes to tmp_path: written into
    the real checkout, it stopped a 38-service deploy on 2026-12-24."""
    from unittest.mock import patch

    captured: list[int] = []

    async def fake_dry(args):
        captured.append(args.days)
        return {"dry_run": True, "days": args.days}

    async def fake_gen(args):
        captured.append(args.days)
        return {"dry_run": False, "days": args.days, "check_14_status": "MEASURED"}

    with patch.object(replay, "REPO", tmp_path), patch.object(replay, "dry_run", new=fake_dry), \
            patch.object(replay, "generate", new=fake_gen), patch("builtins.print"):
        assert replay.main(["--dry-run"]) == 0
        assert replay.main([]) == 0
        assert replay.main(["--days", "90"]) == 0
    assert captured == [30, 180, 90]
    assert [p.name for p in tmp_path.rglob("*.json")] == ["2026-12-06-lived-block-replay-motor.json"]


def test_main_exits_2_when_check_14_not_measured() -> None:
    from unittest.mock import patch

    async def fake_gen(args):
        return {"dry_run": False, "check_14_status": "NOT_MEASURED", "aborted_reason": "empty_streak=8"}

    with patch.object(replay, "generate", new=fake_gen), patch("builtins.print"):
        assert replay.main(["--days", "180"]) == 2


def test_worst_case_block_fits_3000() -> None:
    """Includes the near-tie header + margin (Orion PR #4348 round 3, Q4)."""
    from orion.substrate.relational.adapters.self_definition_ctx import LIVED_FULL_NEAR_TIE_HEADER

    n = budget.worst_case_block_chars()
    assert n <= budget.BLOCK_MAX
    # The fixture must exercise the longer header, not the clear-pick one.
    from orion.substrate.relational.adapters.self_definition_ctx import lived_gist_lines

    gists = [{"question_id": q, "gist": ("x" * 199) + ".", "written_at": "2026-12-03T00:00:00+00:00"}
             for q in budget.QIDS]
    full = {"question_id": "lived.becoming", "text": "y" * 1200, "written_at": "2026-12-03T00:00:00+00:00",
            "margin": 0.01, "full_cut": False}
    assert lived_gist_lines(gists, full)[-2].startswith(LIVED_FULL_NEAR_TIE_HEADER)
    assert n == len("\n".join(lived_gist_lines(gists, full))) + 1


def test_model_windows_use_the_smallest_per_slot_window() -> None:
    profiles = {
        "a": {"llamacpp": {"model": "m1.gguf", "ctx_size": 262144, "n_parallel": 4}},
        "b": {"strata": {"model_id": "m1", "ctx_size": 131072}},
        "c": {"llamacpp": {"model": "other.gguf", "ctx_size": 1000}},
    }
    assert budget.model_windows_chars({"m1"}, profiles) == {"m1": 65536 * 4}
    per = budget.tally([("m1", 200_000), (None, 10), ("m1", 100)], {"m1": 262144}, 3000)
    assert per["m1"]["over_80pct"] == 0 and per["m1"]["rows"] == 2
    assert per["no trace row"]["window_chars"] == 262144
    assert budget.tally([("m1", 208_000)], {"m1": 262144}, 3000)["m1"]["over_80pct"] == 1


def test_fire_rates_report_a_disjoint_forward_window_and_gate_on_it() -> None:
    """Orion's review of PR #4348, Q2: the newer half is scored against a center built from the
    older half only, and that number gates the eval with the in-sample one."""
    cand = [[1.0, 0.0, 0.0, 0.0]]
    hit, miss = [0.9, 0.1, 0.0, 0.4], [0.0, 0.0, 1.0, 0.0]
    newer = [hit] * 3 + [miss] * 297
    older = [miss] * 300
    mean = ev.mean_vector(newer + older)
    out = ev.fire_rates(newer + older, cand, mean, 0.3)
    assert out["n_newer"] == 300 and out["n_older"] == 300
    assert "oos_forward_older_center_newer_msgs" in out and "oos_backward_newer_center_older_msgs" in out
    assert out["pass"] == (ev.in_band(out["in_sample_all"]) and ev.in_band(out["oos_forward_older_center_newer_msgs"]))
    no_older = ev.fire_rates(newer, cand, ev.mean_vector(newer), 0.3)
    assert no_older["pass"] is False  # no disjoint window: the eval cannot pass


def test_margin_report_counts_turns_that_survive_each_margin() -> None:
    fired = [{"best": "lived.care", "score": 0.41, "margin": 0.12},
             {"best": "lived.alive", "score": 0.33, "margin": 0.03},
             {"best": "lived.becoming", "score": 0.31, "margin": 0.01}]
    out = replay.margin_report(fired)
    assert out["survive_min_margin"] == {"0.02": 2, "0.05": 1, "0.1": 1}
    assert out["turns"][0]["best"] == "lived.care" and out["margin_p50"] == 0.03


def test_lease_hold_proof_no_lease_id() -> None:
    assert replay.lease_hold_proof("postgresql://x", None)["ok"] is False
