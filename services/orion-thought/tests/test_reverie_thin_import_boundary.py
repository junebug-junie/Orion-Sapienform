"""Import-boundary tests: orion-thought's reverie must not load orion.substrate or requests.

The thin orion-thought container ships neither the graph engine nor ``requests``. Importing the reverie
(and its seed module) and building a seed and a plan request must not drag them in, at import or at
call time. Run in a fresh interpreter so prior test imports cannot mask a regression.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _run(code: str) -> subprocess.CompletedProcess:
    service_root = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(service_root), str(repo_root)])
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                          cwd=str(service_root))


def test_importing_and_using_the_reverie_does_not_load_substrate_or_requests() -> None:
    code = (
        "import sys\n"
        "import app.reverie as r, app.reverie_seeds as s\n"
        "rows=[{'faculty':'f','bin':1,'n':60,'mean_p':0.15,'rate':0.40}]\n"
        "seed=s.lost_bet_seeds(rows, spent_refs=set())[0]\n"
        "req=r.build_question_plan_request(seed, correlation_id='c1')\n"
        "assert req.plan.verb_name == 'reverie_question'\n"
        "out=r.check_question({'question':'q?','refs':seed.refs}, seed=seed, open_texts=[])\n"
        "assert out['refused_reason'] is None\n"
        "sub=[m for m in sys.modules if m.startswith('orion.substrate')]\n"
        "assert not sub, sub\n"
        "assert 'requests' not in sys.modules\n"
        "print('ok')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_the_held_now_read_does_not_import_the_servers_now_module() -> None:
    """#4090 review round 2: the read path (fetch with held=, render, seed mapping) must not import
    orion.temporal_self.now (it pulls curiosity and physiology modules); a fault there would read as "the now is
    unavailable". NOW_MAX_HELD_REFS and the seed-cite mark live in orion.schemas.temporal_self."""
    code = (
        "import sys, asyncio, httpx\n"
        "import app.temporal_self_cue as cue, app.reverie as r\n"
        "body={'shown_id':'s','reader_organ':'reverie','since':'2026-12-01T00:00:00+00:00',\n"
        "      'as_of':'2026-12-01T01:00:00+00:00','items':[{'event_id':'memory_episode:m','organ':'memory',\n"
        "      'source_kind':'memory_episode','label':'kept','occurred_at':'2026-12-01T00:30:00+00:00',\n"
        "      'held_refs':['episode_memory:m']}]}\n"
        "seen=[]\n"
        "def h(req):\n"
        "    seen.append(req.url.params.get_list('held')); return httpx.Response(200, json=body)\n"
        "cue._transport=lambda: httpx.MockTransport(h)\n"
        "read=asyncio.run(cue.fetch_now_bounded(1.0, held=['episode_memory:m']))\n"
        "assert read.ok, read.reason\n"
        "assert seen==[['episode_memory:m']]\n"
        "m=r.seed_refs_by_event(read.now.items, r.seed_held_refs(['episode_memory:m']))\n"
        "assert m=={'memory_episode:m':('episode_memory:m',)}, m\n"
        "cue.render_now_block(read.now)\n"
        "assert 'orion.temporal_self.now' not in sys.modules, 'read path imported orion.temporal_self.now'\n"
        "print('ok')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_an_import_failure_reads_as_import_error_not_as_the_server() -> None:
    code = (
        "import asyncio, app.temporal_self_cue as cue\n"
        "async def boom(*a, **k):\n"
        "    raise ModuleNotFoundError(\"No module named 'orion.curiosity'\", name='orion.curiosity')\n"
        "cue._get_now=boom\n"
        "read=asyncio.run(cue.fetch_now_bounded(1.0))\n"
        "assert read.reason=='import_error:orion.curiosity', read.reason\n"
        "print('ok')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
