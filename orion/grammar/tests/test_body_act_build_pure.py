"""The build half of the traverse acts must load without sqlalchemy (the Pi runtime image has none)."""

from __future__ import annotations

import subprocess
import sys

from orion.grammar import body_act_build, body_acts
from orion.grammar.acts import stable_act_id


def test_build_module_imports_without_sqlalchemy() -> None:
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'sqlalchemy' or name.startswith('sqlalchemy.'):\n"
        "            raise ImportError('sqlalchemy is not in the Pi image')\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import orion.grammar.body_act_build as m\n"
        "import orion.schemas.physical_body\n"
        "import orion.embodiment.body_motion_table\n"
        "assert 'sqlalchemy' not in sys.modules\n"
        "print(len(m.build_traverse_acts('orion-x')))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "2"


def test_two_acts_keyed_by_action_id() -> None:
    motor, witness = body_act_build.build_traverse_acts("orion-abc")
    assert motor.act_id == stable_act_id("orion-body-runtime", "traverse", "orion-abc")
    assert witness.act_id == stable_act_id("orion-body-runtime", "traverse", "orion-abc:motion_witnessed")
    assert motor.act_id != witness.act_id


def test_body_acts_re_exports_the_same_objects() -> None:
    assert body_acts.build_traverse_act is body_act_build.build_traverse_act
    assert body_acts.TRAVERSE_HORIZON_SEC == body_act_build.TRAVERSE_HORIZON_SEC
