"""POST /still on orion-vision-edge (shared with frame-router). Stdlib only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request


class StillError(RuntimeError):
    pass


def request_still(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        try:
            code = json.loads(exc.read().decode("utf-8") or "{}").get("error")
        except Exception:  # noqa: BLE001
            code = None
        raise StillError(code or f"http_{exc.code}") from exc
    if not body.get("ok") or not body.get("image_path"):
        raise StillError(str(body.get("error") or "no_image_path"))
    return body