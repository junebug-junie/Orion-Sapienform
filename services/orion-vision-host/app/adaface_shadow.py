"""AdaFace shadow face vector for person crops (2026-12-23, Juniper approved step 1).

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, "Step 1: the face, silently".
Stored next to the facenet vector and read by nothing live: evals/face_model_trial in orion-sql-writer scores it.

What a stored vector is, exactly:
- the most confident face an MTCNN with looser limits than the live one finds in the person crop
  (20 px, no 0.95 cut), cut from the full-size frame
- five points warped to the 112 px layout AdaFace was trained on
- the SUM of the network's output for that face and for its mirror image. ``norm`` is the length of
  that sum, which AdaFace ties to picture quality. The vector is the sum scaled to length 1.
``MODEL_ID`` names the weights and this recipe. Change the recipe, change ``RECIPE``.

``AdaFace.embed_faces`` is the one place that does this. The offline trial (embed.py) calls it too.

Weights and network code: huggingface.co/minchul/cvlface_adaface_ir101_webface12m at a pinned revision, downloaded
at image build. Both files are hash-checked by the Dockerfile and again here, because the network code is executed.
Terms: non-commercial research. Not in git.

Failure is contained exactly as for OSNet (ShadowModel): it costs this vector and nothing else. It also does not load
when that would leave the host under its own memory gate (app/gpu.py), which would stop every detection.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, List, NamedTuple, Optional, Sequence

import numpy as np
from PIL import Image

from .osnet_shadow import ShadowModel, sha256_file

WEIGHTS_REPO = "minchul/cvlface_adaface_ir101_webface12m"
WEIGHTS_REVISION = "54f602a0737bd1ee4a4e7e9fd089a485f397fefd"
PINNED = {
    "model.safetensors": "2ea535a43877bd3de8091903935c783ce335be66a9f8917fae9a7a18ae4bbf56",
    "models/iresnet/model.py": "e31be55c60b538c15151887e911b7535e2f0e1114a13427ba06483e1cd2a63f9",
}
DEFAULT_DIR = "/app/models/adaface"
RECIPE = "5pt-flipsum-fullframe-v1"
MODEL_ID = f"adaface_ir101_webface12m:{RECIPE}:{PINNED['model.safetensors'][:12]}"
FEATURE_DIM = 512
SIDE = 112
MIN_FACE_PX = 20
FINDER_THRESHOLDS = [0.5, 0.6, 0.6]
# Where the eyes, nose and mouth corners sit in the 112 x 112 training layout (ArcFace template).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


class AdafaceHit(NamedTuple):
    vector: List[float]   # unit length
    norm: float           # length of the summed vector before scaling
    face_px: float        # short side of the found face box, in frame pixels
    face_prob: float      # the finder's confidence


def load_network(root: Path, device: str):
    """IR-101 with the pinned weights. Raises on any mismatch. The code is executed only after its hash matched."""
    from safetensors.torch import load_file

    for name, want in PINNED.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"AdaFace file not found at {path}")
        got = sha256_file(path)
        if got != want:
            raise ValueError(f"AdaFace {name} sha256 {got} != pinned {want}")
    # The published module imports a FLOP counter that is not installed here and not needed.
    source = (root / "models/iresnet/model.py").read_text().replace("from fvcore.nn import flop_count", "")
    ns: dict = {"__name__": "adaface_iresnet"}
    exec(compile(source, "adaface_iresnet", "exec"), ns)  # noqa: S102 - hash checked above
    net = ns["IR_101"]((SIDE, SIDE))
    state = {re.sub(r"^(model\.)?net\.", "", k): v for k, v in load_file(str(root / "model.safetensors")).items()}
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)


def straighten(image: Image.Image, points: Sequence[Sequence[float]]) -> Optional[np.ndarray]:
    """The face warped so its five points sit on TEMPLATE, 112 x 112 RGB. None when no warp fits."""
    import cv2

    warp, _ = cv2.estimateAffinePartial2D(np.asarray(points, np.float32), TEMPLATE, method=cv2.LMEDS)
    if warp is None or not np.isfinite(warp).all():
        return None
    return cv2.warpAffine(np.asarray(image), warp, (SIDE, SIDE))


class AdaFace:
    """The finder and the network on one device."""

    def __init__(self, finder: Any, net: Any, device: str) -> None:
        self.finder, self.net, self.device = finder, net, device

    def embed_faces(self, crops: Sequence[Image.Image]) -> List[Optional[AdafaceHit]]:
        """Per crop, its most confident face, or None. One batched pass over all faces."""
        import torch

        faces: List[np.ndarray] = []
        found: List[Optional[tuple]] = []
        for crop in crops:
            found.append(None)
            image = crop.convert("RGB")
            if min(image.size) < MIN_FACE_PX:
                continue
            boxes, probs, points = self.finder.detect(image, landmarks=True)
            if boxes is None or points is None:
                continue
            rows = [j for j in range(len(probs)) if probs[j] is not None]
            if not rows:
                continue
            best = max(rows, key=lambda j: float(probs[j]))
            face = straighten(image, points[best])
            if face is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in boxes[best])
            faces.append(face)
            found[-1] = (min(x2 - x1, y2 - y1), float(probs[best]))
        if not faces:
            return found
        x = torch.from_numpy(np.stack(faces)).permute(0, 3, 1, 2).contiguous().float().div(127.5).sub(1).to(self.device)
        with torch.inference_mode():
            sums = (self.net(x) + self.net(x.flip(-1))).float().cpu().numpy()
        if sums.shape != (len(faces), FEATURE_DIM):
            raise ValueError(f"AdaFace returned shape {sums.shape} for {len(faces)} faces")
        out: List[Optional[AdafaceHit]] = []
        row = iter(sums)
        for item in found:
            if item is None:
                out.append(None)
                continue
            v = next(row)
            n = float(np.linalg.norm(v))
            out.append(AdafaceHit((v / n).tolist(), n, *item) if np.isfinite(n) and n > 0 else None)
        return out


def load_adaface(root: Path, device: str) -> AdaFace:
    net = load_network(root, device)
    from facenet_pytorch import MTCNN

    finder = MTCNN(keep_all=True, device=device, min_face_size=MIN_FACE_PX, thresholds=list(FINDER_THRESHOLDS))
    return AdaFace(finder, net, device)


class AdafaceShadow(ShadowModel):
    tag = "ADAFACE"
    model_id = MODEL_ID
    default_path = DEFAULT_DIR
    switch = "VISION_ADAFACE_ENABLED"
    keeps = "person crops keep their other vectors and get no AdaFace vector"
    default_loader = staticmethod(load_adaface)
    needs_mb = 400   # measured on the P4 2026-12-23: 254 MB of weights, 386 MB reserved at 8 faces

    def face_fn(self, device: str) -> Optional[Callable[[List[Image.Image]], List[Optional[AdafaceHit]]]]:
        """The ``adaface_fn`` for attach_crop_embeddings, or None (disabled / not loadable now)."""
        model = self._ready(device)
        if model is None:
            return None

        def _faces(crops: List[Image.Image]) -> List[Optional[AdafaceHit]]:
            hits = self._counted(lambda: model.embed_faces(crops))
            with self._lock:
                self.vectors += sum(h is not None for h in hits)
            return hits

        return _faces
