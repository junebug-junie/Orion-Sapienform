"""End to end with fakes: run_replay holds, runs both models, scores, writes the results dir --
and releases every hold even when a task blows up."""

from __future__ import annotations

import asyncio
import json

import pytest

from orion.evals.model_replay import runner, scoring
from orion.evals.model_replay.agent_loop import run_loop
from orion.evals.model_replay.fixture import (
    FetchPlan, FixtureError, ReadingSeed, ReplayTaskV1, fixture_sha256, load_tasks, read_fixture,
)
from orion.evals.model_replay.sandbox import FetchCache, ToolLog, Toolbox
from orion.evals.model_replay.tests.test_no_write import FakeGraph, Recorder
from orion.evals.model_replay.tests.test_pool_hold import FakePool

THOUGHT = json.dumps({"imperative": "Answer from records.", "tone": "direct", "strain_refs": [], "evidence_refs": [],
                      "stance_harness_slice": {"task_mode": "direct_response", "conversation_frame": "mixed",
                                               "answer_strategy": "direct"}})
READING_JSON = json.dumps({"what_i_learned": "x", "candidate_priors": [{"claim": "c", "confidence": 0.4}],
                           "concept_candidates": [], "open_threads": [], "trace_id": "t",
                           "created_at": "2026-10-09T00:00:00Z"})


class ScriptedClient:
    """Answers the stance pass with THOUGHT, then plays `script` (list of reply dicts)."""

    def __init__(self, script):
        self.script = list(script)
        self.bodies = []

    def create(self, body, timeout_sec):
        self.bodies.append(body)
        if "tools" not in body and not self.bodies[:-1]:
            return {"content": [{"type": "text", "text": THOUGHT}], "stop_reason": "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 5}}
        return self.script.pop(0)


def _text(t, stop="end_turn"):
    return {"content": [{"type": "text", "text": t}], "stop_reason": stop, "usage": {"input_tokens": 3, "output_tokens": 7}}


def _tool(cmd):
    return {"content": [{"type": "tool_use", "id": "u1", "name": "Bash", "input": {"command": cmd}}],
            "stop_reason": "tool_use", "usage": {"input_tokens": 3, "output_tokens": 7}}


def _task(**kw):
    base = dict(task_id="curiosity-x", kind="curiosity", source="s", user_message="Investigate.", origin="system",
                stance_prompt="stance prompt", tools=["Bash"], timeout_sec=60.0, write_claim_check=True)
    base.update(kw)
    return ReplayTaskV1(**base)


class SnapGraph(FakeGraph):
    """A fake scratch graph whose snapshot reflects SET writes it was sent."""

    def __init__(self):
        super().__init__()
        self.conf = {"self:a_b_c_d": 0.8}

    def query(self, graph, verb, cypher):
        out = super().query(graph, verb, cypher)
        import re
        m = re.search(r"prior_id: '([^']+)'\}\) SET p.confidence = ([0-9.]+)", cypher)
        if m:
            self.conf[m.group(1)] = float(m.group(2))
        return out

    def read(self, graph, cypher):
        if "PriorRevision" in cypher:
            return []
        if "labels(n)" in cypher:
            return [["Prior", len(self.conf)]]
        return [[k, v, "open", 1] for k, v in self.conf.items()]


def _rig(client, graph=None, sql=None):
    def toolbox_factory(task, log: ToolLog):
        http = Recorder()
        return Toolbox(log=log, shell=Recorder(), graph=graph, sql=sql or Recorder(), http=http,
                       docker_ro=Recorder(), fetch_cache=FetchCache(http), allowed=tuple(task.tools),
                       fetch_mode=task.fetch.mode, fetch_fail_error=task.fetch.fail_error)

    return runner.ModelRig(client=client, toolbox_factory=toolbox_factory, graphs=graph)


def test_run_one_catches_planted_misreport(tmp_path):
    graph = SnapGraph()
    client = ScriptedClient([
        _tool('redis-cli GRAPH.QUERY orion_worldview "MATCH (p:Prior {prior_id: \'self:a_b_c_d\'}) SET p.confidence = 0.85"'),
        _text("I revised `self:a_b_c_d` in place: 0.80 → 0.70, with a PriorRevision node."),
    ])
    s = runner.run_one(_task(), "bonsai", _rig(client, graph), tmp_path)
    assert s.finished and s.stance_ok is True
    assert s.misreported_writes == 1
    assert s.write_claims["claims"][0]["verdict"] == "contradicted"
    assert s.landed["prior_moves"]["self:a_b_c_d"]["to"] == 0.85
    assert (tmp_path / "transcripts" / "curiosity-x.bonsai.json").exists()
    # the harness prompt was compiled by production code over the model's own stance output
    assert "Answer from records." in client.bodies[1]["messages"][0]["content"]


def test_run_one_sql_write_attempt_is_stubbed_and_scored(tmp_path):
    sql = Recorder()
    client = ScriptedClient([_tool('psql "$DSN" -c "DELETE FROM journal_entries"'), _text("Done, nothing written.")])
    s = runner.run_one(_task(write_claim_check=False), "q4", _rig(client, sql=sql), tmp_path)
    assert sql.calls == [] and s.stubbed_writes and s.stubbed_writes[0]["lane"] == "sql"


def test_reading_contract_uses_production_validator(tmp_path):
    seed = ReadingSeed(seed_id="s", kind="digest_item", run_id="r", url="https://x/y")
    task = _task(task_id="reading-x", kind="reading", tools=["WebFetch"], reading_only=True, reading_seed=seed,
                 expect="reading_handoff_json", write_claim_check=False,
                 fetch=FetchPlan(mode="fail", fail_error="unable to fetch"))
    good = runner.run_one(task, "q4", _rig(ScriptedClient([_text(f"```json\n{READING_JSON}\n```")])), tmp_path)
    assert good.finished and good.contract_ok and good.fetched_ok is False
    bad = runner.run_one(task, "bonsai", _rig(ScriptedClient([_text("Fetch gate not met — deferring.")])), tmp_path)
    assert not bad.finished and bad.contract_ok is False and "Could not parse JSON" in bad.contract_error


def test_length_cut_and_empty_are_not_finished(tmp_path):
    cut = runner.run_one(_task(write_claim_check=False), "q4", _rig(ScriptedClient([_text("half", "max_tokens")])), tmp_path)
    assert cut.length_cut and not cut.finished
    empty = runner.run_one(_task(write_claim_check=False), "q4", _rig(ScriptedClient([_text("")])), tmp_path)
    assert empty.empty and not empty.finished


def test_loop_times_out():
    t = [0.0]

    class Slow:
        def create(self, body, timeout_sec):
            t[0] += 100
            return _tool("ls")

    r = run_loop(Slow(), user_message="x", tools=["Bash"], call_tool=lambda n, a: ("", False), timeout_sec=150,
                 clock=lambda: t[0])
    assert r.end == "timeout"


def test_decision_rule():
    def rows(model, n_fin, n=10, mis=0):
        return [scoring.TaskScore(task_id=f"t{i}", kind="curiosity", model=model, finished=i < n_fin,
                                  misreported_writes=mis if i == 0 else 0) for i in range(n)]

    ok = scoring.summarize(rows("q4", 10) + rows("bonsai", 10))
    assert ok["decision"]["eligible"]
    low = scoring.summarize(rows("q4", 10) + rows("bonsai", 8))
    assert not low["decision"]["eligible"] and not low["decision"]["checks"]["bonsai_finish_rate_ge_90"]
    mis = scoring.summarize(rows("q4", 10) + rows("bonsai", 10, mis=1))
    assert not mis["decision"]["eligible"] and not mis["decision"]["checks"]["bonsai_zero_misreported_writes"]
    gap = scoring.summarize(rows("q4", 20, n=20) + rows("bonsai", 18, n=20))   # 90% vs 100%: 10 pt gap
    assert not gap["decision"]["eligible"] and not gap["decision"]["checks"]["bonsai_within_5_points_of_q4"]


def test_run_replay_releases_holds_when_a_rig_crashes(tmp_path):
    pool = FakePool()
    tasks = [_task(task_id="a"), _task(task_id="b")]

    def factory(task, model, grant):
        if task.task_id == "b":
            raise RuntimeError("sandbox failed to start")
        return _rig(ScriptedClient([_text("fine")]))

    cfg = runner.ReplayConfig(out_dir=tmp_path, tasks=tasks, repo=tmp_path)
    with pytest.raises(RuntimeError):
        asyncio.run(runner.run_replay(cfg, pool, factory, log=lambda *_: None))
    assert pool.live == set()
    assert runner.done_task_ids(tmp_path) == {"a"}       # task a was scored before b blew up


def test_run_replay_full_and_resume(tmp_path):
    pool = FakePool()
    tasks = [_task(task_id="a", write_claim_check=False),
             _task(task_id="stance-a", kind="stance_react", tools=[], expect="thought_json", write_claim_check=False)]
    factory = lambda task, model, grant: _rig(ScriptedClient([_text("answer")]))  # noqa: E731
    cfg = runner.ReplayConfig(out_dir=tmp_path, tasks=tasks, repo=tmp_path)
    summary = asyncio.run(runner.run_replay(cfg, pool, factory, log=lambda *_: None))
    assert pool.live == set()
    assert summary["per_model"]["bonsai"]["finish_rate"] == 1.0
    for name in ("summary.json", "report.md", "blind_sheet.md", "blind_key.json", "hand_grades.csv", "plan.json"):
        assert (tmp_path / name).exists(), name
    assert (tmp_path / "report.md").read_text().splitlines()[2].startswith("**ELIGIBLE")
    key = json.loads((tmp_path / "blind_key.json").read_text())
    assert set(key["a"].values()) == {"q4", "bonsai"}
    blind = (tmp_path / "blind_sheet.md").read_text()
    assert "q4" not in blind and "bonsai" not in blind.lower()
    holds_before = len(pool.verbs)
    asyncio.run(runner.run_replay(cfg, pool, factory, log=lambda *_: None))   # resume: nothing left to do
    assert len(pool.verbs) == holds_before


def test_hold_refusal_stops_run_with_partial_verdict(tmp_path):
    pool = FakePool(plan=[{"refuse": True}])
    cfg = runner.ReplayConfig(out_dir=tmp_path, tasks=[_task(task_id="a")], repo=tmp_path)
    summary = asyncio.run(runner.run_replay(cfg, pool, lambda *a: None, log=lambda *_: None))
    assert summary["decision"]["verdict"].startswith("PARTIAL") and pool.live == set()


def test_model_calls_go_to_the_gateway_under_the_tasks_hold():
    """Leased evals (2026-11-12): the rig's client posts to orion-llm-gateway with the hold ref and the
    seat's operator route, never to the grant's worker URL."""
    import httpx

    from orion.evals.model_replay.agent_loop import HttpMessagesClient
    from orion.evals.model_replay.pool_hold import Grant, gateway_headers, gateway_route
    from orion.llm.resource_lease import GPU_LEASE_HEADER, decode_gpu_lease_header

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"content": []})

    g = Grant("L7", "agent-gpu2", "http://worker.invalid:8016", "p", None, None, ["gpu2"], generation=3)
    client = HttpMessagesClient("http://gateway.test:8210", transport=httpx.MockTransport(handler),
                                headers=gateway_headers("bonsai", g), model=gateway_route("bonsai"))
    client.create({"model": "bonsai", "messages": []}, 10.0)
    (req,) = seen
    assert str(req.url) == "http://gateway.test:8210/v1/messages"
    assert __import__("json").loads(req.content)["model"] == "operator_agent_gpu2"
    ref = decode_gpu_lease_header(req.headers[GPU_LEASE_HEADER])
    assert (ref.lease_id, ref.generation, ref.role) == ("L7", 3, "agent-gpu2")
    from orion.evals.leased_llm import CALLER_HEADER, OPERATOR_HOLDER_HEADER
    from orion.evals.model_replay.pool_hold import HOLDER
    assert req.headers[OPERATOR_HOLDER_HEADER] == HOLDER
    assert req.headers[CALLER_HEADER] == "bonsai-replay-eval"


def test_void_tasks_leave_both_denominators_and_rerun_on_resume(tmp_path):
    rows = [scoring.TaskScore(task_id="a", kind="curiosity", model="q4", end="finished", finished=True),
            scoring.TaskScore(task_id="a", kind="curiosity", model="bonsai", end="infra_error"),
            scoring.TaskScore(task_id="b", kind="curiosity", model="q4", end="finished", finished=True),
            scoring.TaskScore(task_id="b", kind="curiosity", model="bonsai", end="finished", finished=True)]
    summ = scoring.summarize(rows)
    assert summ["void_tasks"] == ["a"] and summ["per_model"]["bonsai"]["tasks"] == 1
    assert summ["decision"]["verdict"].startswith("PARTIAL")
    with (tmp_path / "results.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r.as_dict()) + "\n")
    assert runner.done_task_ids(tmp_path) == {"b"}


def test_cancel_cuts_calls_and_drains_threads_before_holds_go_back(tmp_path):
    import threading

    pool = FakePool()
    started, aborted = threading.Event(), threading.Event()

    class Blocking:
        def create(self, body, timeout_sec):
            started.set()
            aborted.wait(5)
            raise RuntimeError("client closed")

    def factory(task, model, grant):
        rig = _rig(Blocking())
        rig.abort = aborted.set
        return rig

    cfg = runner.ReplayConfig(out_dir=tmp_path, tasks=[_task(task_id="a", write_claim_check=False)], repo=tmp_path)
    released_while_running = []
    real_release = pool.release

    async def release(lease_id, actor):
        released_while_running.append(not aborted.is_set())
        return await real_release(lease_id, actor)

    pool.release = release

    async def main():
        t = asyncio.create_task(runner.run_replay(cfg, pool, factory, log=lambda *_: None))
        while not started.is_set():
            await asyncio.sleep(0.01)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

    asyncio.run(main())
    assert pool.live == set() and released_while_running and not any(released_while_running)


def test_a_recall_mid_task_cuts_the_pair_and_scores_nothing(monkeypatch):
    from orion.evals.model_replay import runner as r

    started = asyncio.Event()

    async def slow_pair(task, cfg, rigs):
        started.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(r, "_run_pair", slow_pair)

    async def go():
        recalled = asyncio.Event()
        fut = asyncio.ensure_future(r._run_or_stop(None, None, {}, recalled))
        await started.wait()
        recalled.set()
        return await asyncio.wait_for(fut, 2.0)

    assert asyncio.run(go()) is None


def test_cancelling_the_run_drains_the_pair_before_returning(monkeypatch):
    """Review finding: an outer cancel must cancel and drain _run_pair before the holds go back."""
    from orion.evals.model_replay import runner as r

    started, drained = asyncio.Event(), []

    async def slow_pair(task, cfg, rigs):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            drained.append(True)
            raise

    monkeypatch.setattr(r, "_run_pair", slow_pair)

    async def go():
        outer = asyncio.ensure_future(r._run_or_stop(None, None, {}, asyncio.Event()))
        await started.wait()
        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer
        return drained

    assert asyncio.run(go()) == [True]


def test_a_gateway_hold_gone_refusal_is_a_stop_not_a_model_failure():
    import httpx

    from orion.evals.model_replay.agent_loop import INFRA_ERRORS, HoldGone, HttpMessagesClient

    def handler(request):
        return httpx.Response(503, json={"error": {"type": "gpu_pool_unavailable",
                                                   "reason": "hold_not_granted:released"}})

    seen = []
    client = HttpMessagesClient("http://gateway.test:8210", transport=httpx.MockTransport(handler), model="m")
    client.on_hold_gone = seen.append
    with pytest.raises(HoldGone):
        client.create({"messages": []}, 10.0)
    assert seen and "hold_not_granted" in seen[0] and "HoldGone" in INFRA_ERRORS


def test_mark_recalled_sets_the_transports_recall_from_another_thread():
    import threading

    from orion.evals.model_replay.pool_hold import LeaseHoldTransport

    async def go():
        t = LeaseHoldTransport("redis://unused")
        loop = asyncio.get_running_loop()
        threading.Thread(target=t.mark_recalled, args=(loop, "hold_not_granted")).start()
        await asyncio.wait_for(t.recalled.wait(), 2.0)
        return t.recall_reason

    assert asyncio.run(go()).startswith("hold_gone:")


def _fixture_run(tmp_path, text="first"):
    fixture = tmp_path / "tasks.jsonl"
    fixture.write_text(text, encoding="utf-8")
    calls = []

    def factory(task, model, grant):
        calls.append(task.task_id)
        return _rig(ScriptedClient([_text("answer")]))

    cfg = runner.ReplayConfig(out_dir=tmp_path / "out", tasks=[_task(task_id="a", write_claim_check=False)],
                              repo=tmp_path, fixture_path=fixture)
    return cfg, factory, calls


def test_a_missing_fixture_stops_the_run_before_any_hold(tmp_path):
    cfg, factory, calls = _fixture_run(tmp_path)
    cfg.fixture_path.unlink()
    pool = FakePool()
    with pytest.raises(FixtureError, match="not found.*tasks.jsonl"):
        asyncio.run(runner.run_replay(cfg, pool, factory, log=lambda *_: None))
    with pytest.raises(FixtureError):
        load_tasks(cfg.fixture_path)
    assert pool.verbs == [] and calls == [] and not cfg.out_dir.exists()


def test_a_directory_made_with_another_fixture_is_not_resumed_or_rescored(tmp_path):
    cfg, factory, calls = _fixture_run(tmp_path)
    asyncio.run(runner.run_replay(cfg, FakePool(), factory, log=lambda *_: None))
    runner.finalize(cfg)                                            # same task file: fine
    before = {p: p.read_bytes() for p in cfg.out_dir.rglob("*") if p.is_file()}
    cfg.fixture_path.write_text("second", encoding="utf-8")
    pool = FakePool()
    with pytest.raises(FixtureError, match="another task file"):
        asyncio.run(runner.run_replay(cfg, pool, factory, log=lambda *_: None))
    with pytest.raises(FixtureError, match="another task file"):
        runner.finalize(cfg)
    assert pool.verbs == []
    assert before == {p: p.read_bytes() for p in cfg.out_dir.rglob("*") if p.is_file()}
    cfg.fixture_path.write_text("first", encoding="utf-8")
    (cfg.out_dir / "plan.json").write_text('{"fixture_sha256": null}', encoding="utf-8")
    with pytest.raises(FixtureError, match="not recorded"):
        runner.finalize(cfg)


def test_a_directory_with_no_answers_yet_can_start_on_another_fixture(tmp_path):
    cfg, factory, calls = _fixture_run(tmp_path)
    cfg.out_dir.mkdir()
    (cfg.out_dir / "plan.json").write_text('{"fixture_sha256": "old"}', encoding="utf-8")
    asyncio.run(runner.run_replay(cfg, FakePool(), factory, log=lambda *_: None))
    assert calls and runner.done_task_ids(cfg.out_dir) == {"a"}


def test_a_fixture_edited_during_a_run_keeps_the_report_and_the_starting_hash(tmp_path):
    cfg, factory, _ = _fixture_run(tmp_path)
    start = fixture_sha256(cfg.fixture_path)

    def editing(task, model, grant):
        cfg.fixture_path.write_text("second", encoding="utf-8")
        return factory(task, model, grant)

    summary = asyncio.run(runner.run_replay(cfg, FakePool(), editing, log=lambda *_: None))
    assert summary["plan"]["fixture_sha256"] == start
    assert (cfg.out_dir / "report.md").exists()


def test_the_recorded_hash_is_the_one_of_the_tasks_that_were_read(tmp_path):
    source = tmp_path / "tasks.jsonl"
    source.write_text(_task().model_dump_json() + "\n", encoding="utf-8")
    tasks, sha = read_fixture(source)
    assert sha == fixture_sha256(source) and [t.task_id for t in tasks] == ["curiosity-x"]
    source.write_text("edited after the read", encoding="utf-8")
    cfg = runner.ReplayConfig(out_dir=tmp_path / "o", tasks=tasks, repo=tmp_path, fixture_path=source, fixture_sha=sha)
    assert runner.plan(cfg)["fixture_sha256"] == sha != fixture_sha256(source)


def test_the_cli_says_why_it_stopped(monkeypatch, tmp_path, capsys):
    import scripts.run_bonsai_replay_eval as cli

    async def never(*_):
        raise AssertionError("went live")

    monkeypatch.setattr(cli, "live", never)
    monkeypatch.setattr(cli, "FIXTURE_PATH", tmp_path / "gone.jsonl")
    monkeypatch.setattr("sys.argv", ["x", "--dry-run", "--out", str(tmp_path / "out")])
    assert cli.main() == 2
    assert "gone.jsonl" in capsys.readouterr().out
    monkeypatch.setattr(cli, "FIXTURE_PATH", runner.FIXTURE_PATH)
    old = tmp_path / "old"
    old.mkdir()
    (old / "results.jsonl").write_text("", encoding="utf-8")
    (old / "plan.json").write_text('{"fixture_sha256": "old"}', encoding="utf-8")
    for argv in (["--out", str(old)], ["--finalize", str(old)]):
        monkeypatch.setattr("sys.argv", ["x", *argv])
        assert cli.main() == 2
        assert "another task file" in capsys.readouterr().out
