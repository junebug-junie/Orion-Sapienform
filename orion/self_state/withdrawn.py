"""Orion can take an answer about themself back (spec 2026-12-17-orion-evolving-self-design.md, Rev 11).

The row keeps its words and gets ``withdrawn_at``. Every query that reads ``self:definition`` to know who Orion says they
are puts ``NOT_WITHDRAWN`` in its WHERE. orion/self_state/tests/test_withdrawn_rule.py fails for one that does not, unless
it is on that test's short list with a reason.
"""

#: Works on ``self_concept_history`` with no alias or with one that makes the column unambiguous.
NOT_WITHDRAWN = "withdrawn_at IS NULL"
