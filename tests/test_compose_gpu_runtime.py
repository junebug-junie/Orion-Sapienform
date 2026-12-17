"""A compose service that asks for an NVIDIA card must also say `runtime: nvidia`.

Without it Docker hands the card over but systemd never hears of it. The next
`systemctl daemon-reload` on the host then takes the card away from the running
container. On 2026-12-16 that left five athena containers without a GPU for 42
hours, and three on circe (issue #5345).

`runtime: nvidia` refuses a PCI bus id, so a card is named by UUID or index.
"""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PCI_BUS_ID = re.compile(r"\b[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b", re.IGNORECASE)


class _Loader(yaml.SafeLoader):
    pass


# Compose-specific tags (!override, !reset): keep the value, drop the tag.
def _untagged(loader, _suffix, node):
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    return loader.construct_scalar(node)


_Loader.add_multi_constructor("!", _untagged)


def _env(svc: dict) -> dict:
    env = svc.get("environment") or {}
    if isinstance(env, dict):
        return env
    return dict(str(item).partition("=")[::2] for item in env)


def _asks_for_nvidia(svc: dict) -> bool:
    if svc.get("gpus"):
        return True
    # Any runtime named here must be nvidia: an override must not take it away.
    if "runtime" in svc:
        return True
    if str(_env(svc).get("NVIDIA_VISIBLE_DEVICES") or "void") not in ("void", "none"):
        return True
    if any("nvidia" in str(d) for d in svc.get("devices") or []):
        return True
    node = svc
    for key in ("deploy", "resources", "reservations"):
        node = node.get(key)
        if not isinstance(node, dict):  # absent, or `!reset null`
            return False
    return any(
        {"gpu", "nvidia"} & set(d.get("capabilities") or []) or d.get("driver") == "nvidia"
        for d in node.get("devices") or []
    )


def _without_runtime(doc: dict) -> list[str]:
    return [
        name
        for name, svc in (doc.get("services") or {}).items()
        if isinstance(svc, dict) and _asks_for_nvidia(svc) and svc.get("runtime") != "nvidia"
    ]


def _compose_files() -> list[Path]:
    return sorted(ROOT.glob("services/*/*compose*.y*ml"))


def _load(text: str) -> dict:
    return yaml.load(text, Loader=_Loader) or {}


def test_the_check_finds_the_gpu_services_we_run():
    """An empty file list would pass every test below."""
    seen = {
        path.parent.name
        for path in _compose_files()
        for svc in (_load(path.read_text()).get("services") or {}).values()
        if isinstance(svc, dict) and _asks_for_nvidia(svc)
    }
    assert {"orion-biometrics", "orion-hub", "orion-vision-host", "orion-llamacpp-host"} <= seen


def test_every_gpu_service_uses_the_nvidia_runtime():
    bad = [
        f"{path.relative_to(ROOT)}: {name}"
        for path in _compose_files()
        for name in _without_runtime(_load(path.read_text()))
    ]
    assert bad == [], (
        "These services ask for a GPU without `runtime: nvidia`, so the next "
        "`systemctl daemon-reload` on the host takes the GPU away:\n" + "\n".join(bad)
    )


def test_no_card_is_named_by_pci_bus_id():
    bad = []
    for path in [*_compose_files(), *sorted(ROOT.glob("services/*/.env_example"))]:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.lstrip().startswith("#") and PCI_BUS_ID.search(line):
                bad.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert bad == [], "`runtime: nvidia` does not start with a PCI bus id; use the GPU UUID:\n" + "\n".join(bad)


def test_the_check_sees_every_way_to_ask_for_a_card():
    doc = _load(
        """
services:
  all_cards: {gpus: all}
  pinned: {deploy: {resources: {reservations: {devices: [{driver: nvidia, device_ids: ["0"], capabilities: [gpu]}]}}}}
  no_driver: {deploy: {resources: {reservations: {devices: [{capabilities: [gpu]}]}}}}
  by_env: {environment: [NVIDIA_VISIBLE_DEVICES=all]}
  by_env_map: {environment: {NVIDIA_VISIBLE_DEVICES: "0"}}
  by_device: {devices: ["/dev/nvidia0:/dev/nvidia0"]}
  by_cdi: {devices: ["nvidia.com/gpu=all"]}
  other_runtime: {runtime: runc, gpus: all}
  taken_away: {runtime: runc}
  fine: {runtime: nvidia, gpus: all}
  hidden: {environment: [NVIDIA_VISIBLE_DEVICES=void]}
  reset: {deploy: !reset null}
  no_gpu: {image: x}
"""
    )
    assert _without_runtime(doc) == [
        "all_cards", "pinned", "no_driver", "by_env", "by_env_map", "by_device", "by_cdi",
        "other_runtime", "taken_away",
    ]
