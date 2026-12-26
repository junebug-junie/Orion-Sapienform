from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "door_memory_eval", Path(__file__).resolve().parents[1] / "evals/run_door_memory_live_eval.py")
door = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(door)
T0 = datetime(2026, 12, 26, tzinfo=timezone.utc)


def bet(i, place, door_counts, result):
    counts = [{"level": "skill", "successes": 90, "failures": 10}, {"level": "situation", "successes": 45, "failures": 5},
              {"level": "place", "successes": door_counts[0], "failures": door_counts[1]}]
    return dict(bet_id=f"b{i}", session_id=f"s{i}", placed_at=T0 + timedelta(hours=i), place=place, counts=counts, result=result)


def test_a_door_that_always_fails_is_priced_better_with_its_history():
    rows = [bet(i, "zelda:1:115:N", (0, 5 + i % 3), "failure") for i in range(25)]
    out = door.judge(rows)["dungeons"]
    assert out["verdict"] == "better" and out["error_with_door"] < out["error_without_door"]


def test_doors_without_history_and_overworld_doors_do_not_count_as_dungeon_evidence():
    rows = [bet(i, "zelda:1q2:119:N", (0, 0), "failure") for i in range(25)]
    rows += [bet(100 + i, "zelda:0:119:S", (0, 5), "failure") for i in range(25)]
    out = door.judge(rows)
    assert out["dungeons"]["verdict"] == "pending" and out["dungeons"]["n_scored"] == 0 and out["dungeons"]["bets"] == 25
    assert out["overworld"]["n_scored"] == 25
