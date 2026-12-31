"""Orion's tests on their own mind: leave one thing out of what a run is shown, at random, and see what changes.

Design: docs/superpowers/specs/2026-12-30-orion-runs-experiments-on-their-own-mind-design.md (issue #3291).

* ``never_touch.py``: the runs no test may touch, with the reason for each.
* ``draw.py``: which of the others go without the feed: a random draw in blocks of eight.
* ``grade.py``: the answer, worked out once at the end.
* ``store.py``: the two tables, orion_self_test and orion_self_test_draw.
* ``evals/run_replay_eval.py``: can such a test give an answer? Replayed on past runs.

Nothing here is called by a live run yet, and no prompt reads it.
"""
