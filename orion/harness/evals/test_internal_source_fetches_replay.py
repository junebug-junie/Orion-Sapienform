"""Gate for the #4506 replay eval: one Bash step with dig + psql is two rows."""
# Example text: the pet names in this file are made up.
from orion.harness.evals.internal_source_fetches_replay import replay


def _use(tid, cmd):
    return {"raw": {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": cmd}}]}}}


def _result(tid, text):
    return {"raw": {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": tid, "content": text}]}}}


def test_replay_counts_invocations_not_tool_uses():
    out = replay([
        _use("a", 'python -P -m orion.dig know ruperto; psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 1"'),
        _result("a", "ok"),
        _use("b", 'psql "$ORION_CURIOSITY_PG_DSN" -c "SELECT 2"'),
        _result("b", "ok"),
    ])
    assert out["rows_by_kind"] == {"dig": 1, "self_model": 2}
    assert out["tool_uses"] == 2
    assert out["multi_invocation_tool_uses"] == 1
