# orion/spark/concept_induction

The drive, tension, and goal-proposal code (`DriveEngine`, bucket-voting, `GoalProposalEngine`) was deleted on 2026-07-30. No field-native replacement exists yet. Do not rebuild it from `orion/autonomy/drives_and_autonomy_retrospective.md` without first reading `orion/sentience_striving_program/README.md` §8 and confirming a field-native replacement is what you are building.

Concept extraction, clustering, embedding, dossier, identity, profile repository, graph materialization, and the summarizer (the reason `bus_worker.py`'s `ConceptWorker` exists) are untouched. They run on every intake event.

`services/orion-field-digester` has a similar decay-cadence bug class. See its `CLAUDE.md`.
