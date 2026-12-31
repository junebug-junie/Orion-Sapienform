"""POST /api/privacy/taken-back   {"words": "<an outgoing text>"} -> {"held": true|false}: whether a text repeats what Juniper took back.
The limits, the count and the answer are ``taken_back``; the caller is orion/memory/mesh_edge.py ``ask_hub``."""
from __future__ import annotations

from typing import Dict

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orion.docker_callers import is_docker_network_caller
from orion.memory.mesh_edge import ASK_WORDS, TAKEN_BACK_PATH, MeshEdgeUnavailable, fold_words, normalize
from scripts.taken_back import GOVERNOR, LimitReached, look

MAX_CHARS = 2_000_000
router = APIRouter(tags=["privacy"])


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    words: str = Field(max_length=MAX_CHARS)


@router.post(TAKEN_BACK_PATH)
def taken_back(request: Request, body: AskBody) -> Dict[str, bool]:     # not async: it hashes and waits for Postgres
    """Held or not held. Only for a caller on one of athena's Docker networks, where the harness governor is. Hub has no logins, so
    this keeps out the house network and Tailscale, not another container on athena."""
    address = str(getattr(request.client, "host", "") or "")
    if not address or not is_docker_network_caller(address):
        raise HTTPException(status_code=403, detail={"why": "Hub answers this only to the services on its own machine"})
    folded = fold_words(normalize(body.words))
    if len(folded) > ASK_WORDS:
        raise HTTPException(status_code=413, detail={"why": f"the text is longer than {ASK_WORDS} words"})
    try:
        return {"held": look(folded, GOVERNOR, address)}
    except LimitReached as exc:
        raise HTTPException(status_code=429, detail={"why": str(exc)}) from None
    except MeshEdgeUnavailable as exc:
        raise HTTPException(status_code=503, detail={"why": str(exc)}) from None
