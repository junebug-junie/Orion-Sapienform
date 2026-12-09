"""Mutation eval for the claim lock pool and the PoolTimeout wait (2026-12-09).

Each mutant undoes one piece of the fix for the 12-08 PoolTimeout burst (150 failed runs): claims
on their own pool with a short wait, and a PoolTimeout in a duplicate-safe step parked and replayed.
Every mutant must make tests/test_pool_timeout_and_claim_lock.py fail. A survivor means a test passes
for the wrong reason. No database needed. Restores every file it touches.

    PYTHONPATH=. python services/orion-durable-runs/evals/pool_claim_mutations.py
"""
import os
import subprocess
import sys
from pathlib import Path

SVC = str(Path(__file__).resolve().parents[1])
WT = str(Path(SVC).parents[1])
PY = sys.executable
MUTANTS = [
 ("claim draws from the shared pool", "app/admission_runtime.py",
  "        pool = self.lock_pool if self.lock_pool is not None else self.pool\n", "        pool = self.pool\n"),
 ("exhausted claim pool raises", "app/admission_runtime.py",
  "                yield False\n                return\n", "                raise\n"),
 ("claim waits the pool default", "app/admission_runtime.py",
  "pool.connection(timeout=wait)", "pool.connection()"),
 ("pool timeout not classified", "app/admitted_graph.py",
  "        if _is_pool_timeout(exc):\n            return POOL_TIMEOUT, exc\n", ""),
 ("pool timeout ignores the opt-in", "app/admitted_graph.py",
  "    if case in (LOST_IN_FLIGHT, POOL_TIMEOUT):", "    if case == LOST_IN_FLIGHT:"),
 ("pool wait mislabelled", "app/admitted_graph.py",
  'POOL_TIMEOUT: "pool_wait"', 'POOL_TIMEOUT: "listener_wait"'),
 ("claim pool back to 8", "app/settings.py",
  'claim_lock_pool_max: int = Field(32,', 'claim_lock_pool_max: int = Field(8,'),
]
env = dict(os.environ, PYTHONPATH=f"{WT}:{SVC}")
tests = ["tests/test_pool_timeout_and_claim_lock.py"]
survivors = []
for name, rel, old, new in MUTANTS:
    path = os.path.join(SVC, rel)
    src = open(path).read()
    assert src.count(old) == 1, (name, src.count(old))
    open(path, "w").write(src.replace(old, new))
    try:
        r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-W", "ignore", *tests],
                           cwd=SVC, env=env, capture_output=True, text=True, timeout=120)
        killed = r.returncode == 1   # test failures only: an import/collection crash is not a kill
    finally:
        open(path, "w").write(src)
    print(("KILLED  " if killed else "SURVIVED") + "  " + name, flush=True)
    if not killed:
        survivors.append(name)
print(f"{len(MUTANTS) - len(survivors)}/{len(MUTANTS)} killed")
sys.exit(1 if survivors else 0)
