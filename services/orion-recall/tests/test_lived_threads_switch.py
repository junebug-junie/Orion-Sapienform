"""RECALL_CHAT_THREADS_ENABLED ships off: Juniper switches it on herself, in a step of its own (what must be true first is in .env_example)."""

import re
from pathlib import Path

from app.settings import Settings

SERVICE = Path(__file__).resolve().parents[1]


def test_the_switch_is_off_in_settings_compose_and_the_template():
    assert Settings.model_fields["RECALL_CHAT_THREADS_ENABLED"].default is False
    assert "${RECALL_CHAT_THREADS_ENABLED:-false}" in (SERVICE / "docker-compose.yml").read_text()
    template = (SERVICE / ".env_example").read_text()
    assert re.findall(r"^RECALL_CHAT_THREADS_ENABLED=(.*)$", template, re.M) == ["false"]
    assert "Juniper has read the three real days" in template.split("RECALL_CHAT_THREADS_ENABLED=")[0].rsplit("\n\n", 1)[-1][-900:]
