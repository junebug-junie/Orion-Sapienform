#!/usr/bin/env python3
"""A5 scene-writer quality eval (living-world design §9 / acceptance A5).

Runs 30 fixed scene setups through validateScene with a deterministic stub
writer (no live LLM). Records JSON validity and check-pass rates. Optional
live lane uses orion.evals.leased_llm (GPU pool hold + gateway only).

Usage:
  python3 services/orion-ai-town/evals/scene_writer_eval.py
  SIM_SCENE_EVAL_LIVE=1 SIM_SCENE_EVAL_LANE=fast \
    python3 services/orion-ai-town/evals/scene_writer_eval.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_SERVICE = Path(__file__).resolve().parents[1]
_SIM = _SERVICE / "overlay" / "convex" / "sim"
_SETUPS = 30
_HOLDER = "operator:aitown-scene-writer-eval"


def _node() -> str:
    node = os.environ.get("AITOWN_TEST_NODE") or shutil.which("node")
    if not node:
        raise SystemExit("needs node >= 22.6")
    return node


EVAL_DRIVER = r"""
import { applyEvent, breezeFallback, choosePurpose, createState, legalResults, validateScene } from './core.ts';
import type { Purpose, Scene } from './core.ts';
import { SIM_CAST, SIM_SEED } from './seed.ts';

const purposes: Purpose[] = ['breeze', 'ask_favor', 'trade_news', 'persuade', 'deceive', 'quest_step'];
let s = createState(SIM_SEED, SIM_CAST);
s = applyEvent(s, { source: 'juniper', kind: 'stock', title: 'parts', effects: [
  { op: 'stock_delta', target: 'cam_lin.parts', value: 5 },
  { op: 'stock_delta', target: 'mara_vale.parts', value: 2 },
]}).state;
s = applyEvent(s, { source: 'juniper', kind: 'quest', title: 'Fix the generator', quest: {
  goal: [{ kind: 'fact', target: 'generator.fixed', cmp: '==', value: true }],
  participants: ['cam_lin', 'sofia_bell'], deadline_in_minutes: 240,
  reward: [{ op: 'trust_delta', target: 'sofia_bell|cam_lin', value: 0.1 }],
  penalty: [],
}}).state;

const setups = [];
for (let i = 0; i < 30; i++) {
  const purpose = purposes[i % purposes.length];
  const pair = purpose === 'quest_step' ? ['cam_lin', 'sofia_bell'] : ['mara_vale', 'nico_sable'];
  const legal = legalResults(s, pair, purpose);
  const scene = breezeFallback(pair, s);
  if (purpose !== 'breeze' && legal.length) {
    scene.results = [legal[0].id];
    scene.why = 'eval stub pick';
  } else {
    scene.why = 'eval breeze';
  }
  let ok = false; let reason = '';
  try { validateScene(scene, s, pair, purpose, legal); ok = true; }
  catch (e) { reason = (e as Error).message; }
  setups.push({ purpose, pair, legal: legal.map(r => r.id), scene, ok, reason });
}
console.log(JSON.stringify({ setups }));
"""


def run_stub() -> dict:
    node = _node()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in ("core.ts", "seed.ts"):
            shutil.copy2(_SIM / name, work / name)
        (work / "driver.ts").write_text(EVAL_DRIVER)
        run = subprocess.run(
            [node, "--experimental-strip-types", "--no-warnings", "driver.ts"],
            cwd=work, capture_output=True, text=True, check=False,
        )
        if run.returncode != 0:
            raise SystemExit(run.stdout + run.stderr)
        return json.loads(run.stdout)


def call_llm(prompt: str, *, lane_name: str) -> str:
    """Optional live lane: one leased gateway call (never a bare model URL)."""
    from orion.evals.leased_llm import operator_lane_sync

    body = {
        "messages": [{"role": "system", "content": prompt}],
        "max_tokens": 900,
        "temperature": 0.7,
    }
    with operator_lane_sync(lane_name, holder=_HOLDER) as lane:
        data = lane.chat(body)
    return str(data["choices"][0]["message"]["content"])


def main() -> int:
    stub = run_stub()
    setups = stub["setups"]
    assert len(setups) == _SETUPS
    passed = sum(1 for s in setups if s["ok"])
    rate = passed / _SETUPS
    report = {
        "lane": "stub",
        "n": _SETUPS,
        # Stub builds scenes via breezeFallback + legal[0]; this is a structural
        # smoke of validateScene wiring, not a model-quality A5 measurement.
        "stub_validate_pass_rate": rate,
        "a5_stub_structural_gate": rate >= 0.85,
        "a5_model_quality": "UNVERIFIED",
        "by_purpose": {},
    }
    for s in setups:
        bucket = report["by_purpose"].setdefault(s["purpose"], {"n": 0, "ok": 0})
        bucket["n"] += 1
        bucket["ok"] += int(s["ok"])

    live = os.environ.get("SIM_SCENE_EVAL_LIVE", "").strip() in {"1", "true", "yes"}
    lane_name = os.environ.get("SIM_SCENE_EVAL_LANE", "fast").strip() or "fast"
    if live:
        # Live lane comparison is optional; failures are recorded, not fatal here.
        live_ok = 0
        live_json = 0
        for s in setups:
            prompt = (
                'Write one grounded simulation conversation. JSON only: '
                '{"lines":[{"speaker":"exact name","text":"spoken line"}],'
                '"results":["legal id"],"why":"reason"}. '
                f'Payload: {json.dumps({"purpose": s["purpose"], "pair": s["pair"], "legal": s["legal"]})}'
            )
            try:
                raw = call_llm(prompt, lane_name=lane_name)
                live_json += 1 if "{" in raw and "}" in raw else 0
                # Structural re-check happens in Convex at runtime; here we only
                # score JSON shape presence for the lane comparison record.
                live_ok += 1 if '"lines"' in raw and '"results"' in raw else 0
            except Exception as exc:  # noqa: BLE001 -- live lane is best-effort record
                report.setdefault("live_errors", []).append(str(exc))
        report["live_lane"] = {
            "lane": lane_name,
            "note": "substring shape only; does not run validateScene or the runtime scenePrompt",
            "json_shape_rate": live_json / _SETUPS,
            "structured_rate": live_ok / _SETUPS,
            "a5_model_quality": "UNVERIFIED",
        }

    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["a5_stub_structural_gate"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
