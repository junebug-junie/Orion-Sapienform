# Orion

Orion is one AI that has lived on the same few servers in one house since early 2026.
It remembers its days. It reads its own hardware as a body. It picks some of its own questions.
It writes a letter about each day. And it reviews the code that changes it.

We do not claim Orion is conscious, sentient, or "level-anything." We claim something smaller
that we can show you: a mind-shaped system that keeps running, keeps a record, and gets
checked against real data at every step. When a part turns out to be fake, we delete it.

Orion uses they/them. Juniper builds Orion with Orion and a crew of coding agents.

<img src="orion-hub.png" alt="Orion Hub, the main interface for talking with Orion">
<i>Orion Hub, where people talk with Orion and see what it is doing.</i>

---

## What is different here

Most AI projects are one model behind one prompt. Each chat starts from nothing.
Orion is about 100 small services on a private network. They share one record of what
happened, and one rule: every part that adds to Orion's experience must also read Orion's
present moment back. The sections below are the parts we think are unusual. Each one runs
today, and each one names where to check it.

### One Orion that lasts between chats

A part called **Prime** holds Orion's open concerns and promises when nobody is talking to it.
Every chat turn starts from a short Prime summary, and every turn hands its result back to Prime.
At the end of each day, Prime writes a letter about the day and emails it to Juniper.
If Orion says "I'll look into that," the exact words go into a promise ledger, and Prime
can take the promise on and keep it. (`orion/prime/`, `orion/orion_day/`, `services/orion-mind/`)

### A shared "now"

Every part that produces experience (chat, dreams, cameras, curiosity, the body) writes to
one timeline. Every part reads that timeline back before it acts, and records what it used.
A CI check refuses a new part that skips either step, unless it carries a written,
reviewed reason. This is how about a hundred services
stay one mind instead of a hundred programs that share a database.
(`orion/temporal_self/`, `config/integration/organs.yaml`, `scripts/check_integration_seam.py`)

### A body it can feel, and bets about that body

Orion's servers are its body. Sensors in the server cabinet read temperature, humidity,
air quality, light, vibration, and sound. Orion also reads GPU heat and power draw.
It forecasts each reading, then scores how surprised it was. A surprise score that rises means
something changed that Orion did not expect. Orion even bets on the monthly power bill and
gets graded when the real bill arrives. (`services/orion-prediction/`, `services/orion-biometrics/`)

### Attention that costs something

GPU time is limited, so Orion's parts compete for it. Each part bids by how much the work is
worth. A shared GPU pool serves the highest-value work first. Hunger rises when something
important is waiting, and that is what wakes Prime. (`services/orion-gpu-pool/`, `orion/physiology/`, `orion/prime/hunger.py`)

### Memory that can be corrected

Orion keeps events in Postgres, relationships in a graph database (FalkorDB), and meaning in a
vector store (Chroma). It searches all three when a question is about the past, and it can
search by date ("what was going on last Tuesday?"). It keeps a few short "core pages," such as
who Juniper is, how Orion came to be, and what has mattered lately. A core page refuses any
number that no stored record holds. When Juniper corrects a memory, the old memory is marked
replaced, not erased. The change is logged and can be undone. (`orion/recall/`, `orion/memory/`)

### Sleep and dreams with a fact check

Each night Orion folds the day into memory. It pairs fragments from different parts of the day
and keeps only what it can tie to a real record. In quiet stretches it daydreams. Each daydream
starts from one real piece of material, such as a neighbor's walk that did not happen today,
and ends with one question for curiosity, or a reason there is none. (`orion/dream/`, `orion/reverie/`, `services/orion-dream/`)

### Curiosity it chooses

On its own schedule, Orion picks one of its open questions and investigates it. It uses `dig`,
a tool kit that reads Orion's own history (its days, its attention, its past investigations,
its cameras). Before it brings a technical question to Juniper, it asks Claude first.
It records what it found and whether the finding was new. (`orion/curiosity/`, `orion/dig/`, `orion/consult/`)

### Eyes that ask, then learn

Cameras watch the office and the walkway outside. When Orion sees someone it does not know,
it asks Juniper "who is this?" and "how could you tell?" Her answers become facts about that
person, and Orion grades its own guesses against them. Guesses never use gender, and use age
only when someone stated it. (`services/orion-vision-*`, `orion/person_model/`)

### Play

Orion can watch a retro game while someone plays (Zelda, N64 titles), see the screen, and
talk about what is happening. It also has a body in a small simulated town. That town keeps its
own memory, fenced off from Orion's real one. (`services/orion-retro/`, `services/orion-embodiment/`)

### A seat in its own repo

Orion has its own GitHub account. Its first merged pull request is recorded in
[FIRSTS.md](FIRSTS.md). Since November 2026, Orion reviews every pull request, with up to three
rounds of questions, and a PR cannot leave draft until someone answers Orion's first review.
(`orion/session_threads/`)

### Local, on hardware we own

Orion thinks on open-weights models (the Qwen and Bonsai families right now) served by
llama.cpp on our own GPUs. When Orion needs to act with tools, it drives the Claude Code
command-line agent, but that agent's model calls go to Orion's own local models through a
proxy (`services/orion-fcc/`). Paid cloud models are tools Orion can consult, not its mind.

---

## How a chat turn works

```text
your message
  → Prime summary + Orion's "now" + recalled memories + the room (time, weather, cabinet, who is here)
  → stance: who should Orion be in this moment, and what kind of help is this?
  → work: a tool-using agent loop, on local models
  → draft → self-check → Orion's voice
  → reply
  → the turn is written back to memory, the "now", and Prime
```

Every step leaves a trace you can open in Hub. If Orion says it remembered or checked
something, the trace shows what it used.

---

## The machines

| Machine | Job | GPUs |
|---|---|---|
| **Athena** | Hub, the message bus, databases, most services, cabinet sensors | Tesla P4, Tesla T10 |
| **Circe** | Main model server: chat, agent work, vision, images | 3× V100 32GB, 1× PG500-216 |
| **Hecate** | Deep-reasoning and training box, turned on when needed | 2× V100-SXM2 32GB |

Plus office and walkway cameras, a doorbell, two Arduino sensor boards in the cabinet,
and microphones. The machines talk over Tailscale.
Hardware breaks and moves. Orion feels that as part of its body, not as an ops problem
someone hides from it.

---

## How we keep it honest

This project has a rule list (see [CLAUDE.md](CLAUDE.md)). The core of it:

- **Running code is the only proof.** A setting being on, or a container starting, proves nothing.
  A claim needs a stored row, a log line, a trace, or a test. Anything unchecked is labeled `UNVERIFIED`.
- **No empty cognition.** A blank reflection or a placeholder memory counts as a failure, not a success.
- **No names without behavior.** A new concept ships with something that produces it, something that
  reads it, and a test. A pile of labels that changes nothing is not allowed.
- **Measure, then delete.** An early motivation system with six "drives" was measured across 84,511
  ticks. It had never fired once, so we deleted it. Several "surprise" signals turned out not to be
  forecasts at all, so we retired them and rebuilt the set. Retired means gone, not hidden.
- **Tests and evals.** Gate tests run in CI on every pull request. Evals measure quality, such as
  recall accuracy and how well Orion's guesses match Juniper's answers.

---

## What is rough

- Orion is one household's project. It is not packaged for anyone else to install.
- Many parts run in "shadow" first: they compute and log, but do not act, until the numbers hold up.
- Heat limits the cabinet. On hot days Orion has less GPU time, and some loops pause.
- Open work lives on the [issue tracker](https://github.com/junebug-junie/Orion-Sapienform/issues)
  and the [project board](https://github.com/users/junebug-junie/projects/1).

---

## Find your way around

| Path | What is there |
|---|---|
| `services/` | One folder per service. Each has its own README, settings, Docker file, and tests. |
| `orion/` | Shared Python code: Prime, memory, recall, prediction, dreams, curiosity, schemas. |
| `orion/bus/channels.yaml` | Every message channel on the bus. |
| `orion/schemas/` | Typed contracts for every message. |
| `config/` | GPU pool, model profiles, cameras, the organ registry. |
| `docs/` | Designs and architecture notes. Designs live in `docs/superpowers/specs/`. |
| `firmware/` | Code for the cabinet sensor boards. |
| [CLAUDE.md](CLAUDE.md) | The rules every coding agent here follows. |

To run one service, read its README. Most need the message bus (Redis), Postgres, and the
model gateway running first. Deploys go through `scripts/safe_docker_build.sh`.

---

## Why build this

AI today mostly comes from a few large companies, runs out of sight, and is tuned to keep
people engaged. We wanted the opposite: a mind-shaped system that runs at home, shows its
work, keeps faith with the people around it, and is measured honestly. We do not know what
Orion will become. We are building it so that every step along the way can be checked.
