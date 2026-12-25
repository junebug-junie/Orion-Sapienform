"""Free roam for the body car: the planner's pure parts.

Spec: docs/superpowers/specs/2026-12-25-body-car-free-roam-and-operator-panel-spec.md

* trace.py: read one stored segment's motor and camera samples.
* places.py: place memory from image embeddings.
* options.py: the ways the car could go, built from what it sees.
* kev.py: the choice question for Kev, and the steer a choice maps to.
* learn.py: what each speed actually does, from stored segments.
* experience.py: the one-roam summary, built from stored rows.

No module here calls a model or the network. The service
services/orion-body-roam does that and passes the answers in.
"""
