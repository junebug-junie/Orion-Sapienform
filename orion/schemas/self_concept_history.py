"""Append-only, versioned history of Orion's own self-concept claims --
the identity.yaml-replacement store named in the self-model rebuild arc's
design doc (docs/superpowers/specs/2026-09-03-orion-endogenous-self-model-
and-journal-design.md).

Additive to identity.yaml, not a replacement of it (explicit non-goal in
that doc). Producers: Orion's own self-inquiry definition (live). Retired, rows
stay: Layer 3's LLM reflection (2026-10-30) and Self Atlas's per-cluster
LLM-written descriptions (2026-11). Every claim is
diffable/revertable against its evidence, unlike an in-place identity.yaml
edit -- append-only means rollback never loses history, it only changes
what "current" resolves to (latest row per concept_id by created_at).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_serializer

# `curiosity_self_inquiry`: Orion's own `:SelfDefinition` node, written during a
# self-inquiry curiosity run and mirrored here by Hub
# (orion/curiosity/self_inquiry.py). The only producer whose content is
# first-person and authored by Orion rather than induced from Orion's records.
# "layer3_reflect" has had no writer since 2026-10-30 (self-study reflection retired) and
# "self_atlas_cluster" none since 2026-11 (Self Atlas retired); both stay so their
# historical rows still validate.
# "core_page_fold": a core memory page (concept_id "page:<slug>": "page:juniper", "page:origin",
# "page:lately") folded by orion-durable-runs from cited records (orion/memory/pages/juniper.py,
# origin.py, lately.py; shared fold.py).
# ADDITIVE on an extra="forbid" Literal: deploy orion-sql-writer (validates the row) before
# orion-durable-runs publishes the first page.
SelfConceptHistoryProducer = Literal["layer3_reflect", "self_atlas_cluster", "curiosity_self_inquiry", "core_page_fold"]
# Only concept_id self:definition / self:body set this. NULL means the writer never adopted the
# field (older rows, core pages, lived answers, the hand-written anchor).
# For self.now, an unchanged sitting stamps reaffirmed_at / reaffirmed_count / reaffirmed_run_id
# on the standing row in place instead of minting a photocopy version (issue #5527); "unchanged"
# stays in this Literal for historical rows and self:body / anatomy.made_of lineage.
# "unreadable": the rendered row exists but its text could not be read. The
# prior_entry_id stays, so the link is not dropped. A missing row stays no_prior.
# Text column, no CHECK: a writer that has not adopted the word refuses the row.
RetestOutcome = Literal["moved", "unchanged", "no_prior", "unreadable"]
ChangeNoteBy = Literal["orion", "hub"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class SelfConceptHistoryV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=_utc_now)
    concept_id: str
    # Monotonically increasing per concept_id, computed by the producer at
    # write time (query current max + 1) -- informational, not load-bearing
    # for correctness: "current" is defined as latest row by created_at per
    # concept_id, matching this repo's other append-only history tables
    # (journal_entries, chat_stance_belief_log, self_knowledge_items).
    version: int = 1
    content: str
    evidence_refs: list[str] = Field(default_factory=list)
    produced_by: SelfConceptHistoryProducer
    # Append-only lineage for self:definition. prior_entry_id points at the row the
    # prompt rendered, never at the model's own `revises` claim. NULL prior with a
    # set retest_outcome means no_prior. change_note is set on self.now rows (what
    # moved and why, or the split note on the first self.now row) and stays NULL on
    # pre-split anatomy.made_of rows, self:body, core pages, and lived answers.
    # Omitted from the dump when None, so a page fold or a lived answer stays a
    # valid payload for a writer that has not adopted the columns yet.
    prior_entry_id: str | None = None
    retest_outcome: RetestOutcome | None = None
    change_note: str | None = None
    change_note_by: ChangeNoteBy | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_lineage(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            for key in ("prior_entry_id", "retest_outcome", "change_note", "change_note_by"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data
