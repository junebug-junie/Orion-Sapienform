"""AdaFace shadow face vector (2026-12-23): stored next to facenet, never used to name anyone.

docs/superpowers/specs/2026-12-23-face-teaches-body-person-learning-design.md, step 1. Under test: which crops get
one, that a failure costs only this vector, that all five fields reach the artifact, that no vector reaches the
detection JSON on disk, and that the pinned files are the same everywhere. The real-weights test runs where the
weights are (the built image, or VISION_ADAFACE_TEST_DIR) and skips elsewhere.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pytest
from PIL import Image

from app import adaface_shadow as ada
from app import runner as runner_mod
from app.artifacts import build_artifact_payload
from app.crop_embeddings import ADAFACE_KEYS, CROP_KEYS, VECTOR_KEYS, attach_crop_embeddings
from app.models import VisionResult
from app.runner import VisionRunner
from orion.vision.zones import Zone

SERVICE = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.environ.get("VISION_ADAFACE_TEST_DIR") or ada.DEFAULT_DIR)
W, H = 1000, 1000
ZONES = {"walkway": [Zone(name="walkway", polygon=((0.0, 0.35), (1.0, 0.35), (1.0, 1.0), (0.0, 1.0)), embed=True)]}
HIT = ada.AdafaceHit([1.0] + [0.0] * 511, 21.123456, 33.333, 0.98765)


class _Faces:
    def __init__(self, hits=None, fail=False):
        self.hits, self.fail, self.calls = hits, fail, []

    def __call__(self, crops):
        self.calls.append(len(crops))
        if self.fail:
            raise RuntimeError("cuda oom")
        return [HIT] * len(crops) if self.hits is None else self.hits


def _objs():
    return [{"label": "person", "score": 0.9, "box_xyxy": [600.0, 600.0, 700.0, 900.0]},
            {"label": "dog", "score": 0.9, "box_xyxy": [800.0, 700.0, 900.0, 800.0]},
            {"label": "person", "score": 0.8, "box_xyxy": [200.0, 500.0, 300.0, 800.0]}]


def _run(objects, faces, *, want_faces=True, stream_id="walkway", face_fn=None):
    request = {"want_crop_embeddings": True, "want_crop_faces": want_faces, "stream_id": stream_id}
    return attach_crop_embeddings(
        objects, Image.new("RGB", (W, H)), request=request, params={},
        embed_fn=lambda crops: np.ones((len(crops), 4), dtype=np.float32), zones_by_stream=ZONES, model_id="m",
        embed_profile="embed_image", min_score=0.35, face_fn=face_fn,
        osnet_fn=lambda crops: np.ones((len(crops), 512), dtype=np.float32), osnet_model_id="osnet",
        adaface_fn=faces, adaface_model_id=ada.MODEL_ID)


# --- which crops ------------------------------------------------------------------------------


def test_every_person_crop_with_a_face_gets_all_five_fields() -> None:
    faces, objs = _Faces([HIT, None]), _objs()
    stats = _run(objs, faces)
    person, dog, no_face = objs
    assert faces.calls == [2]                            # one pass, person crops only
    assert person["adaface_embedding"] == HIT.vector and person["adaface_model_id"] == ada.MODEL_ID
    assert (person["adaface_norm"], person["adaface_face_px"], person["adaface_face_prob"]) == (21.1235, 33.3, 0.9877)
    assert dog["embedding"] is not None and all(dog[k] is None for k in ADAFACE_KEYS)
    # Looked and found no face: the model id alone. The same crop with the model off has no id.
    assert no_face["adaface_model_id"] == ada.MODEL_ID
    assert all(no_face[k] is None for k in ADAFACE_KEYS if k != "adaface_model_id")
    assert stats["adaface"] == 1 and "adaface_error" not in stats


def test_a_face_only_adaface_can_see_is_kept_and_saves_no_picture() -> None:
    objs = _objs()
    _run(objs, _Faces(), face_fn=lambda crops: [None] * len(crops))
    assert objs[0]["adaface_embedding"] is not None
    assert objs[0]["face_embedding"] is None and objs[0]["face_thumb_ref"] is None


@pytest.mark.parametrize("kw", [{"want_faces": False}, {"stream_id": "no-zones-on-file"}])
def test_not_asked_for_faces_or_no_zones_means_no_adaface(kw) -> None:
    faces, objs = _Faces(), _objs()
    _run(objs, faces, **kw)
    assert faces.calls == [] and all(o.get("adaface_embedding") is None for o in objs)


def test_switched_off_means_no_adaface_keys_at_all() -> None:
    objs = _objs()
    assert _run(objs, None)["adaface"] == 0
    assert not any(k in o for o in objs for k in ADAFACE_KEYS)


# --- a failure costs only this vector ---------------------------------------------------------


@pytest.mark.parametrize("faces", [_Faces(fail=True), _Faces([HIT])], ids=["raises", "wrong count"])
def test_failure_or_wrong_count_drops_only_adaface(faces) -> None:
    objs = _objs()
    stats = _run(objs, faces, face_fn=lambda crops: [([1.0, 0.0], 0.99, None)] * len(crops))
    assert stats["adaface_error"] == 1 and stats["embedded"] == 3 and stats["faces"] == 2
    assert [o["adaface_model_id"] for o in objs] == [f"failed:{ada.MODEL_ID}", None, f"failed:{ada.MODEL_ID}"]
    assert all(o[k] is None for o in objs for k in ADAFACE_KEYS if k != "adaface_model_id")
    assert all(o["embedding"] is not None for o in objs)
    assert objs[0]["osnet_embedding"] is not None and objs[0]["face_embedding"] is not None


def test_load_failure_is_named_and_retried_only_after_the_window() -> None:
    now, calls = [0.0], []

    def bad(path, device):
        calls.append(device)
        raise FileNotFoundError("no weights")

    sh = ada.AdafaceShadow(enabled=True, weights_path="/nope", loader=bad, clock=lambda: now[0])
    assert sh.face_fn("cuda:0") is None and sh.face_fn("cuda:0") is None and calls == ["cuda:0"]
    st = sh.status()
    assert st["state"] == "failed" and "no weights" in st["last_error"] and st["model_id"] == ada.MODEL_ID
    now[0] = 601.0
    assert sh.face_fn("cuda:0") is None and len(calls) == 2


@pytest.mark.parametrize("spare, loads", [(399, False), (400, True), (None, True)])
def test_it_does_not_load_when_that_would_stop_every_detection(spare, loads) -> None:
    calls = []
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: calls.append(d) or object(),
                           spare_mb=lambda device: spare)
    assert sh.warm("cuda:0") is loads and bool(calls) is loads
    assert loads or ("399 MB above the host's gate" in sh.last_error and sh.status()["state"] == "failed")


def test_spare_memory_counts_the_same_things_as_the_gate(monkeypatch) -> None:
    from app import gpu

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu.GpuInspector, "list_gpus", lambda self: [gpu.GpuInfo(0, "T10", 16000, 2147, 13853)])
    monkeypatch.setattr(gpu, "own_reusable_cache_mb", lambda i: 512)
    assert gpu.spare_above_gate_mb("cuda:0", 1200, 800) == 659
    assert gpu.spare_above_gate_mb("cpu", 1200, 800) is None                 # no gate there


def test_an_unreadable_card_is_a_no(monkeypatch) -> None:
    from app import gpu

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu.GpuInspector, "list_gpus", lambda self: [])
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: object(),
                           spare_mb=lambda device: gpu.spare_above_gate_mb(device, 1200, 800))
    assert sh.warm("cuda:0") is False and "cannot read the graphics memory of cuda:0" in sh.last_error


def test_it_gives_its_memory_back_before_a_detection_is_refused() -> None:
    import asyncio

    from app.scheduler import VisionScheduler

    now, spare = [0.0], [1000]
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: object(), clock=lambda: now[0],
                           spare_mb=lambda device: spare[0])
    assert sh.warm("cuda:0")
    sched = VisionScheduler(devices=["cuda:0"], pick_metric="free_vram_mb", max_inflight=1, max_inflight_per_gpu=1,
                            queue_when_busy=False, max_queue=1, reserve_mb=1200, soft_floor_mb=0, hard_floor_mb=800)
    sched._pick_gpu_index = lambda: None if sh._models or spare[0] < 0 else 0   # full until the silent model lets go
    sched.on_refusal = sh.release

    async def task(pick):
        return pick.device

    assert asyncio.run(sched.submit(task)) == "cuda:0" and sched.hard_floor_refusals_total == 0
    st = sh.status()
    assert st["state"] == "failed" and st["releases"] == 1 and st["last_release_at"] and st["last_error"].startswith("released:")
    assert sh.warm("cuda:0") is False                                        # not straight back in
    now[0], spare[0] = 601.0, 399
    assert sh.warm("cuda:0") is False                                        # still no room
    now[0], spare[0] = 1300.0, 400
    assert sh.warm("cuda:0") is True
    assert sh.status()["spare_mb_at_load"] == 400
    sh.release("again")
    spare[0] = -1                                                            # nothing left to give: refused as before
    assert asyncio.run(sched.submit(task)) == "cpu" and sched.hard_floor_refusals_total == 1


def test_the_service_connects_the_release_to_the_scheduler() -> None:
    assert "self.sched.on_refusal = self.runner.adaface.release" in (SERVICE / "app/main.py").read_text()


def test_the_running_host_asks_before_it_loads(vision_profiles, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(runner_mod, "spare_above_gate_mb", lambda device, reserve, floor: 1)
    r = VisionRunner(profiles=vision_profiles, enabled_names=["embed_image"], cache_dir=str(tmp_path))
    assert r.adaface.face_fn("cuda:0") is None and "not enough graphics memory" in r.adaface.last_error


def test_health_names_an_adaface_load_failure() -> None:
    from app.main import model_degraded_reasons

    assert model_degraded_reasons({"adaface_shadow": {"state": "failed"}}) == ["adaface_shadow_failed"]
    assert model_degraded_reasons({"adaface_shadow": {"state": "loaded"}}) == []


def test_disabled_never_loads() -> None:
    def loader(path, device):  # pragma: no cover - must not run
        raise AssertionError("loaded while disabled")

    sh = ada.AdafaceShadow(enabled=False, weights_path="/x", loader=loader)
    assert sh.face_fn("cpu") is None and sh.warm("cpu") is False and sh.status()["state"] == "disabled"


# --- the finder and the recipe ----------------------------------------------------------------


class _Finder:
    """Canned faces per call: (box, probability, five points)."""

    def __init__(self, *per_crop):
        self.per_crop = list(per_crop)

    def detect(self, image, landmarks):
        assert landmarks is True
        faces = self.per_crop.pop(0)
        if not faces:
            return None, [None], None
        boxes, probs, points = zip(*faces)
        return np.array(boxes, np.float32), list(probs), np.array(points, np.float32)


def _face(x, prob, side=40.0):
    return [x, 10.0, x + side, 10.0 + side * 1.5], prob, ada.TEMPLATE * (side / 112) + [x, 10.0]


def _net(rows):
    """Returns ``rows`` for the faces and again for their mirror images."""
    import torch

    seen = []

    def net(x):
        seen.append(x)
        return torch.tensor(np.asarray(rows, np.float32)[: x.shape[0]])

    net.seen = seen
    return net


def _vec(*head):
    return list(head) + [0.0] * (512 - len(head))


def test_the_most_confident_face_wins_and_the_length_is_the_sum_of_both_passes() -> None:
    crop = Image.new("RGB", (200, 200))
    net = _net([_vec(3.0, 4.0)])
    (hit,) = ada.AdaFace(_Finder([_face(10, 0.70, 60.0), _face(100, 0.95, 30.0)]), net, "cpu").embed_faces([crop])
    assert hit.face_prob == pytest.approx(0.95) and hit.face_px == pytest.approx(30.0)
    assert hit.norm == pytest.approx(10.0)                                  # |(3,4) + (3,4)|
    assert hit.vector[:2] == pytest.approx([0.6, 0.8])
    first, mirror = net.seen
    assert tuple(first.shape) == (1, 3, 112, 112) and bool((mirror == first.flip(-1)).all())


def test_results_stay_with_their_crop_and_nan_loses_only_its_own() -> None:
    crops = [Image.new("RGB", (200, 200))] * 3 + [Image.new("RGB", (19, 200))]   # the last is under 20 px
    finder = _Finder([_face(10, 0.9)], [], [_face(20, 0.8)])
    bad, none, good, tiny = ada.AdaFace(finder, _net([_vec(float("nan")), _vec(0.0, 2.0)]), "cpu").embed_faces(crops)
    assert bad is None and none is None and tiny is None and finder.per_crop == []
    assert good.vector[1] == pytest.approx(1.0) and good.face_prob == pytest.approx(0.8)


# --- the second look, for people far away -------------------------------------------------------


class _Sizes(_Finder):
    """Remembers what it was shown."""

    def __init__(self, *per_crop):
        super().__init__(*per_crop)
        self.seen = []

    def detect(self, image, landmarks):
        self.seen.append(image.copy())
        return super().detect(image, landmarks)


def test_only_the_crop_without_a_face_gets_its_head_enlarged_and_px_stay_frame_pixels() -> None:
    far = Image.new("RGB", (100, 250), (0, 0, 255))
    far.paste((255, 0, 0), (0, 0, 100, 100))                                # the head part, exactly 0.4 of 250
    near = Image.new("RGB", (200, 400))
    finder = _Sizes([_face(10, 0.9, 40.0)], [], [_face(30, 0.8, 45.0)])
    net = _net([_vec(3.0, 4.0)])
    (plain, head), looks = ada.AdaFace(finder, net, "cpu").embed_people([near, far])
    assert looks == 1 and [im.size for im in finder.seen] == [(200, 400), (100, 250), (300, 300)]
    assert np.asarray(finder.seen[2])[..., 0].min() == 255                  # the head and nothing under it
    assert head.model_id == "adaface_ir101_webface12m:5pt-flipsum-fullframe-headx3-v1:2ea535a43877"
    assert head.face_px == pytest.approx(15.0) and head.norm == pytest.approx(10.0) and head.face_prob == pytest.approx(0.8)
    assert plain.model_id == ada.MODEL_ID and plain.face_px == pytest.approx(40.0)
    # The plain face went through the network alone, as it does without a second look.
    assert [x.shape[0] for x in net.seen] == [1, 1, 1, 1]
    (alone,) = ada.AdaFace(_Finder([_face(10, 0.9, 40.0)]), _net([_vec(3.0, 4.0)]), "cpu").embed_faces([near])
    assert plain == alone


@pytest.mark.parametrize("size, looks", [((40, 99), 0), ((40, 100), 1), ((160, 480), 1), ((160, 481), 0), ((481, 200), 0)])
def test_only_a_body_that_can_hide_a_small_face_pays_for_a_second_look(size, looks) -> None:
    hits, n = ada.AdaFace(_Finder([], []), None, "cpu").embed_people([Image.new("RGB", size)])
    assert hits == [None] and n == looks


def test_health_counts_the_enlarged_looks_and_the_faces_they_found() -> None:
    model = ada.AdaFace(_Finder([_face(10, 0.9)], [], [], [_face(10, 0.9)], []), _net([_vec(1.0)]), "cpu")
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: model)
    hits = sh.face_fn("cpu")([Image.new("RGB", (100, 300))] * 3)
    assert [h and h.model_id for h in hits] == [ada.MODEL_ID, ada.HEAD_MODEL_ID, None]
    st = sh.status()
    assert (st["vectors"], st["enlarged_looks"], st["enlarged_faces"], st["runs"]) == (2, 2, 1, 1)


def test_an_enlarged_face_keeps_its_own_id_on_the_object_and_no_face_keeps_the_plain_one() -> None:
    objs = _objs()
    _run(objs, _Faces([HIT._replace(model_id=ada.HEAD_MODEL_ID, face_px=14.04), None]))
    assert objs[0]["adaface_model_id"] == ada.HEAD_MODEL_ID and objs[0]["adaface_face_px"] == 14.0
    assert objs[2]["adaface_model_id"] == ada.MODEL_ID and objs[2]["adaface_embedding"] is None


def test_wrong_dimension_is_an_error_not_a_stored_vector() -> None:
    model = ada.AdaFace(_Finder([_face(10, 0.9)]), _net([[1.0] * 256]), "cpu")
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: model)
    with pytest.raises(ValueError, match="shape"):
        sh.face_fn("cpu")([Image.new("RGB", (200, 200))])
    assert sh.status()["failures"] == 1 and sh.status()["vectors"] == 0 and sh.status()["runs"] == 0


def test_health_says_what_a_pass_costs() -> None:
    model = ada.AdaFace(_Finder([_face(10, 0.9)]), _net([_vec(1.0)]), "cpu")
    sh = ada.AdafaceShadow(enabled=True, weights_path="/x", loader=lambda p, d: model)
    sh.face_fn("cpu")([Image.new("RGB", (200, 200))])
    st = sh.status()
    assert st["runs"] == 1 and 0 < st["run_ms_mean_last_100"] == st["run_ms_max"] and st["counting_since"]
    sh.recent_ms.extend([10.0] * 100 + [400.0] * 100)                        # weeks of fast passes, then a slow stretch
    assert sh.status()["run_ms_mean_last_100"] == 400.0


def test_straighten_puts_the_eyes_where_training_had_them() -> None:
    """A dot at each eye of a tilted, larger face lands on the template."""
    angle, scale = 0.4, 2.0
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    points = ada.TEMPLATE @ turn.T + [200, 100]
    img = np.zeros((500, 500, 3), np.uint8)
    for x, y in points[:2]:
        img[int(y) - 4:int(y) + 5, int(x) - 4:int(x) + 5] = 255
    face = ada.straighten(Image.fromarray(img), points)
    assert face.shape == (112, 112, 3)
    for x, y in ada.TEMPLATE[:2]:
        assert face[int(round(y)), int(round(x))].min() > 200
    assert face[90, 56].max() == 0


# --- where the fields go ----------------------------------------------------------------------


def test_artifact_payload_carries_all_five_fields() -> None:
    objs = _objs()
    _run(objs, _Faces())
    res = VisionResult(corr_id="c", task_type="retina_fast", device="cpu", artifacts={"objects": objs, "frame_width": W})
    person, dog, _ = build_artifact_payload(res).outputs.objects
    assert {k: getattr(person, k) for k in ADAFACE_KEYS} == {k: objs[0][k] for k in ADAFACE_KEYS}
    assert all(getattr(dog, k) is None for k in ADAFACE_KEYS)


@pytest.fixture
def detect(vision_profiles, monkeypatch, tmp_path):
    """The real detect step with a fake detector and fake models: (returned objects, the JSON written to disk)."""
    frame = tmp_path / "f.png"
    Image.new("RGB", (W, H)).save(frame)
    r = VisionRunner(profiles=vision_profiles, enabled_names=["retina_detect_open_vocab", "embed_image"],
                     cache_dir=str(tmp_path))
    monkeypatch.setattr(runner_mod, "detect_images", lambda m, p, images, *a, **k: [_objs() for _ in images])
    monkeypatch.setattr(r.models, "load_grounding_dino", lambda **k: (object(), object()))
    monkeypatch.setattr(r, "_load_embedder", lambda profile, device: (None, None, "m"))
    monkeypatch.setattr(r, "_embed_images", lambda m, p, crops, d: np.ones((len(crops), 4), dtype=np.float32))
    monkeypatch.setattr(r, "_crop_face_fn", lambda p, device: None)
    monkeypatch.setattr(r.osnet, "embed_fn", lambda device: None)
    monkeypatch.setattr(runner_mod, "load_zones_fail_closed", lambda: ZONES)
    monkeypatch.setattr(runner_mod, "_thumb_store", lambda: None)

    def go(faces):
        monkeypatch.setattr(r.adaface, "face_fn", lambda device: faces)
        out = r._run_detect_grounding_dino(
            r.profiles.get_profile("retina_detect_open_vocab"),
            {"image_path": str(frame), "stream_id": "walkway", "want_crop_embeddings": True, "want_crop_faces": True}, "cpu")
        return out, json.loads(Path(out["artifact_path"]).read_text())

    return go, r


def test_no_vector_reaches_the_detection_json_on_disk(detect) -> None:
    go, _ = detect
    out, disk = go(_Faces())
    sent = [o for o in out["objects"] if o["label"] == "person"]
    kept = [o for o in disk["objects"] if o["label"] == "person"]
    assert len(sent) == len(kept) == 2 and all(o["adaface_embedding"] for o in sent)
    assert all(not set(VECTOR_KEYS) & set(o) for o in disk["objects"])
    assert not any(isinstance(v, list) and len(v) > 4 for o in disk["objects"] for v in o.values())
    assert kept[0]["adaface_norm"] == 21.1235                                # the plain numbers may stay


def test_a_failed_crop_pass_leaves_no_half_written_field(detect, monkeypatch) -> None:
    go, _ = detect

    def half_done(objects, *a, **k):
        objects[0].update(dict.fromkeys(CROP_KEYS, "half"))
        raise RuntimeError("boom")

    monkeypatch.setattr(runner_mod, "attach_crop_embeddings", half_done)
    out, _ = go(_Faces())
    assert len(out["objects"]) == 3 and out["crop_embeddings"]["error"] == 1
    assert not any(k in o for o in out["objects"] for k in CROP_KEYS)
    assert set(ADAFACE_KEYS) < set(CROP_KEYS) and set(VECTOR_KEYS) < set(CROP_KEYS)


# --- the pinned files and the switch ----------------------------------------------------------


def test_load_refuses_a_missing_or_wrong_file_before_running_its_code(tmp_path) -> None:
    pytest.importorskip("safetensors")
    with pytest.raises(FileNotFoundError):
        ada.load_network(tmp_path, "cpu")
    for name in ada.PINNED:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("raise SystemExit('this code must never run')")
    with pytest.raises(ValueError, match="sha256"):
        ada.load_network(tmp_path, "cpu")


def test_dockerfile_pins_the_same_files_as_the_loader() -> None:
    df = (SERVICE / "Dockerfile").read_text()
    url = re.search(r"ARG ADAFACE_BASE_URL=(\S+)", df).group(1)
    assert url == f"https://huggingface.co/{ada.WEIGHTS_REPO}/resolve/{ada.WEIGHTS_REVISION}"
    assert f"ARG ADAFACE_WEIGHTS_SHA256={ada.PINNED['model.safetensors']}" in df
    assert f"ARG ADAFACE_CODE_SHA256={ada.PINNED['models/iresnet/model.py']}" in df
    for name, arg in (("model.safetensors", "WEIGHTS"), ("models/iresnet/model.py", "CODE")):
        assert f'"$ADAFACE_BASE_URL/{name}" -o {ada.DEFAULT_DIR}/{name}' in df
        assert f'"$ADAFACE_{arg}_SHA256  {ada.DEFAULT_DIR}/{name}" | sha256sum -c -' in df


def test_ships_on_everywhere_with_the_same_folder() -> None:
    from app.settings import Settings

    s, env, compose = Settings(), (SERVICE / ".env_example").read_text(), (SERVICE / "docker-compose.yml").read_text()
    assert s.VISION_ADAFACE_ENABLED is True and s.VISION_ADAFACE_DIR == ada.DEFAULT_DIR
    assert "VISION_ADAFACE_ENABLED=true" in env and f"VISION_ADAFACE_DIR={ada.DEFAULT_DIR}" in env
    assert "VISION_ADAFACE_ENABLED=${VISION_ADAFACE_ENABLED:-true}" in compose
    assert f"VISION_ADAFACE_DIR=${{VISION_ADAFACE_DIR:-{ada.DEFAULT_DIR}}}" in compose


@pytest.mark.skipif(not (WEIGHTS / "model.safetensors").is_file(), reason="the weights are in the built image only")
def test_real_weights_load_strictly_and_embed() -> None:
    net = ada.load_network(WEIGHTS, "cpu")
    noise = Image.fromarray(np.random.RandomState(0).randint(0, 255, (200, 200, 3), np.uint8))
    model = ada.AdaFace(_Finder([_face(10, 0.9)], [_face(100, 0.9)], [_face(10, 0.9)]), net, "cpu")
    a, b, again = model.embed_faces([noise, noise, noise])
    assert len(a.vector) == 512 and np.linalg.norm(a.vector) == pytest.approx(1.0, abs=1e-5) and a.norm > 0
    assert np.allclose(a.vector, again.vector, atol=1e-5)                    # the same face, the same answer
    assert float(np.dot(a.vector, b.vector)) < 0.999                         # not a constant output
