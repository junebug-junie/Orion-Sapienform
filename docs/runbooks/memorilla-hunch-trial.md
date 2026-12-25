# Run sheet: the Memorilla hunch trial

Design: [2026-12-25-memorilla-hunch-trial-design.md](../superpowers/specs/2026-12-25-memorilla-hunch-trial-design.md). None of the hecate steps have been run. Times are estimates.

**Book it with Juniper first.** hecate's model has to stop, so this needs her yes, a start time, and an end time. Ask her in the same message whether her old messages may be copied to hecate for step 7. Check that no other session has hecate booked.

| | |
|---|---|
| Must stop on hecate | `agent-deep`, the deep thinker. It uses both cards, so all of it stops, though the trial needs one card. Lapilli too, if it is the one running |
| What waits | Deep Thinker chat, and project steps that run on hecate |
| Disk on hecate | 29 GB of models in `/mnt/models/hunch-trial`, and 7 GB for the container image. Free space there: not checked |
| Card time | About 2 hours. Book 4 |
| Private files | `~/.orion/hunch-trial` on each host, readable by the owner only |

Run each host's commands from this branch's checkout. On hecate the primary checkout is `/mnt/scripts/Orion-Sapienform`; start step 1 there. On athena, `PY=/mnt/scripts/Orion-Sapienform/.venv/bin/python` and `ORION_BUS_URL` must be set.

## Before the booking (no card used)

1. hecate, a checkout, the pinned clone and the container (15 min): `git fetch origin feat/memorilla-hunch-trial && git worktree add --detach ../Orion-Sapienform-hunch FETCH_HEAD && cd ../Orion-Sapienform-hunch && git clone https://github.com/snap-stanford/memorilla.git ~/memorilla && git -C ~/memorilla checkout df9034559101f54008b7a4dc73b6d6bc3f33150e && docker build -t orion-hunch-trial -f orion/memory/hunch/Dockerfile orion/memory/hunch`
2. hecate, prove the code path there (2 min): `GPU=none MEMORILLA=~/memorilla scripts/memorilla_hunch_box.sh dry-run`
3. hecate, models (30 min at 20 MB/s): `MODELS=/mnt/models/hunch-trial scripts/memorilla_hunch_box.sh fetch`
4. athena, invented days and recall's rewrites (10 min, waits its turn for a seat): `$PY scripts/memorilla_hunch_trial.py build && $PY scripts/memorilla_hunch_trial.py rewrites --part invented && ssh hecate@hecate mkdir -p -m 700 .orion/hunch-trial && scp -p ~/.orion/hunch-trial/invented-*.jsonl hecate@hecate:.orion/hunch-trial/`

## In the booking

5. Free the cards. Follow step 2, "Un-lend both cards", in [hecate-deep-thinking.md](hecate-deep-thinking.md), and wait until its query prints nothing. Do not use a debug lane: it closes itself after 30 minutes with no seat held, and this trial never holds one. Then stop the engine, from hecate's primary checkout, not the trial's: `ORION_DEPLOY_ASK="Stop agent-deep on hecate for up to 4 hours for the Memorilla trial" services/orion-vllm-host/scripts/hecate-deep.sh stop`
6. hecate, is the port sound? (up to 60 min): `GPU=0 MODELS=/mnt/models/hunch-trial MEMORILLA=~/memorilla scripts/memorilla_hunch_box.sh port-check`. **If it does not end with `"ok": true`, stop here** and go to step 9.
7. hecate, the invented days (20 min): `GPU=0 MODELS=/mnt/models/hunch-trial MEMORILLA=~/memorilla scripts/memorilla_hunch_box.sh run --part invented`
   athena, the first verdict: `scp -p hecate@hecate:.orion/hunch-trial/{port-check.json,invented-ranks.jsonl} ~/.orion/hunch-trial/ && $PY scripts/memorilla_hunch_trial.py verdict`. **Go on only if it says `RUN_REAL`.**
   athena, real messages and their rewrites (15 min): `$PY scripts/memorilla_hunch_trial.py export-real && $PY scripts/memorilla_hunch_trial.py rewrites --part real && scp -p ~/.orion/hunch-trial/real-*.jsonl hecate@hecate:.orion/hunch-trial/`
8. hecate, real messages (45 min): `GPU=0 MODELS=/mnt/models/hunch-trial MEMORILLA=~/memorilla scripts/memorilla_hunch_box.sh run --part real`
9. Give the cards back. Use "Go back" (step 4) in [hecate-deep-thinking.md](hecate-deep-thinking.md), run one real deep thinker turn, and tell Orion it is over.

## After the booking

10. athena, judge and final verdict (1 to 2 hours, lowest priority): `scp -p hecate@hecate:.orion/hunch-trial/real-ranks.jsonl ~/.orion/hunch-trial/ && $PY scripts/memorilla_hunch_trial.py judge && $PY scripts/memorilla_hunch_trial.py verdict`
11. Delete the copied messages: `ssh hecate@hecate "find .orion/hunch-trial -name 'real-*' -delete" ; find ~/.orion/hunch-trial -name 'real-docs.jsonl' -delete -o -name 'real-probes.jsonl' -delete -o -name 'real-rewrites.jsonl' -delete`. The ids and scores stay on athena. Ask Juniper before removing `/mnt/models/hunch-trial`.

If a step stops with `Float16Overflow`, the port is not usable on these cards. Go to step 9 and report `VOID`.

No step prints message text. Do not open the private files in a session that runs on an outside model.
