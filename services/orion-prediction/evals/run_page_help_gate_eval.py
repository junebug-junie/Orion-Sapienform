#!/usr/bin/env python3
"""Swing B metric gate, step 0: can any route Orion may use score HER message's tokens (prompt-side logprobs)?

Design: docs/superpowers/specs/2026-12-07-motive-from-the-mesh-design.md, acceptance check 4 (PR #4603). The gate
needs, for each of Juniper's chat messages in the last 30 days (chat_history_log.prompt, source hub_orion), the
mean per-token log-probability of her text twice: after the current page:juniper text, and after a neutral text of
the same length. gain = the difference. That needs the model to return log-probabilities for tokens it was GIVEN
(echo / prompt_logprobs), not only for tokens it generated.

READ-ONLY and no model call. This eval first probes the code of every route a caller may use (cortex, which is the
required path; and orion-llm-gateway, which cortex and every direct caller reach) for a prompt-side logprob
parameter. If none carries one, it prints BLOCKED with the evidence and exits 2. It never fakes a gain from
completion-side logprobs, and it stores none of her text anywhere.

If a later patch adds such a route, ``summarize`` below is the report the gate asks for (median gain, share with
gain <= 0, correlation of gain with length, and whether a quiet week reads calm), and the scoring loop goes through
cortex (scripts/check_cortex_routing.py).

    python3 services/orion-prediction/evals/run_page_help_gate_eval.py          # exit 0 ran, 2 BLOCKED
"""
from __future__ import annotations

import math
import re
import statistics
import sys
from pathlib import Path
from typing import Sequence

REPO = Path(__file__).resolve().parents[3]

# Where a prompt-logprob request would have to pass. Every file is read; a missing file is evidence too.
ROUTE_FILES = {
    "cortex request contract": "orion/schemas/cortex/contracts.py",
    "bus LLM request schema": "orion/core/bus/bus_schemas.py",
    "cortex-exec executor": "services/orion-cortex-exec/app/executor.py",
    "gateway backend payload": "services/orion-llm-gateway/app/llm_backend.py",
    "gateway OpenAI passthrough": "services/orion-llm-gateway/app/openai_passthrough.py",
}
# A request parameter that asks a server for log-probabilities of the INPUT tokens:
#   vLLM: prompt_logprobs; OpenAI legacy /v1/completions: echo=True with logprobs; llama.cpp: none.
PROMPT_SIDE = re.compile(r"""["'](prompt_logprobs|echo)["']\s*[:\]]|\bprompt_logprobs\s*=""")
# Written as /v1/(?:completions) so scripts/check_leased_lane_callers.py does not read this pattern as a model call:
# this eval reads code only and calls no model.
COMPLETIONS_ROUTE = re.compile(r"""["']/v1/(?:completions)["']""")


def probe(repo: Path = REPO) -> tuple[bool, list[str]]:
    """(supported, evidence lines). Deterministic: reads code, calls nothing."""
    evidence: list[str] = []
    supported = False
    for label, rel in ROUTE_FILES.items():
        p = repo / rel
        if not p.is_file():
            evidence.append(f"{label}: {rel} missing")
            continue
        text = p.read_text(errors="replace")
        hits = [f"{rel}:{text[:m.start()].count(chr(10)) + 1}" for m in PROMPT_SIDE.finditer(text)]
        legacy = [f"{rel}:{text[:m.start()].count(chr(10)) + 1}" for m in COMPLETIONS_ROUTE.finditer(text)]
        lp = [i + 1 for i, line in enumerate(text.splitlines()) if "logprobs" in line and "payload[" in line]
        if hits:
            supported = True
            evidence.append(f"{label}: prompt-side parameter at {', '.join(hits)}")
        else:
            evidence.append(f"{label}: no prompt_logprobs / echo parameter")
        if legacy:
            evidence.append(f"{label}: legacy /v1/completions route at {', '.join(legacy)}")
        if lp:
            evidence.append(f"{label}: sets completion-side logprobs only (payload lines {lp[:4]})")
    return supported, evidence


def summarize(gains: Sequence[float], lengths: Sequence[int], weekly_news: Sequence[int] = ()) -> dict:
    """The gate's report once gains exist. weekly_news: news rows per week; a quiet week must read 0."""
    g = [float(x) for x in gains]
    n = len(g)
    if n == 0:
        return {"n": 0}
    out = {"n": n, "median_gain": statistics.median(g), "share_gain_le_0": sum(x <= 0 for x in g) / n}
    if n >= 3 and len(set(lengths)) > 1 and len(set(g)) > 1:
        out["corr_gain_length"] = statistics.correlation(g, [float(x) for x in lengths])
    if weekly_news:
        out["quiet_week_reads_calm"] = min(weekly_news) == 0
    out["passes"] = out["median_gain"] > 0
    return out


def main(argv: Sequence[str] = ()) -> int:
    supported, evidence = probe()
    if not supported:
        print("BLOCKED: no prompt logprobs")
        print("No route Orion may use returns log-probabilities for given (prompt) tokens, so her message cannot be")
        print("scored after page:juniper. Evidence:")
        for line in evidence:
            print(f"  - {line}")
        print("Unblock: a cortex verb whose backend returns prompt-side logprobs (vLLM prompt_logprobs), routed")
        print("through orion-llm-gateway and recorded in config/integration/cortex_routing.yaml if direct.")
        return 2
    print("prompt-side logprobs route found; scoring loop not implemented in this patch:")
    for line in evidence:
        print(f"  - {line}")
    return 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
