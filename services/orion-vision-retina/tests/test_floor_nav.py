"""Camera reflex for free roam (app/floor_nav.py): synthetic images in, nine free-floor numbers and a
view shift out. No camera, no OpenCV.

Each scene is drawn at 640x480 like the C920 gives it. Rows count from the top: the bottom of the image
is the floor at the bumper.
"""

from __future__ import annotations

import numpy as np
import pytest

from app import floor_nav as fn
from app.floor_nav import FloorNav

H, W = 480, 640
FLOOR = (150, 120, 90)        # a brown floor
WALL = (230, 230, 225)        # a pale wall
BOX = (40, 60, 170)           # a blue box


def scene(floor_from_row: int = 200, *, floor=FLOOR, wall=WALL, noise: int = 6, seed: int = 0) -> np.ndarray:
    """Wall above floor_from_row, floor below it."""
    img = np.empty((H, W, 3), dtype=np.float64)
    img[:floor_from_row] = wall
    img[floor_from_row:] = floor
    if noise:
        img += np.random.default_rng(seed).integers(-noise, noise + 1, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def box(img: np.ndarray, top: int, left: int, right: int, colour=BOX) -> np.ndarray:
    """A thing standing on the floor: from row top down to the bottom of the image."""
    out = img.copy()
    out[top:, left:right] = colour
    return out


def nav_of(img: np.ndarray) -> dict:
    return FloorNav().update(100.0, img)


def test_clear_floor_is_free_in_all_nine_sectors():
    out = nav_of(scene(200))
    assert out["floor_seen"] is True and len(out["free"]) == 9
    # Worked by hand: floor fills rows 200..479 = 280 of 480 rows = 70 of the 120 small rows. The horizon
    # is half the image (60 rows), so every sector reads 1.0.
    assert out["free"] == [1.0] * 9
    assert out["shift_px"] is None, "one frame: no shift can be measured, and that is not zero"


def test_floor_that_ends_early_reads_as_a_share_of_the_way_to_the_horizon():
    # Floor on the bottom 120 rows only = 30 small rows of the 60 to the horizon = 0.5.
    out = nav_of(scene(360))
    assert all(0.45 <= f <= 0.55 for f in out["free"]), out["free"]


def test_a_block_on_the_left_closes_the_left_sectors_only():
    # A box over the left third (x 0..213), standing on the floor from row 300 down.
    out = nav_of(box(scene(200), 300, 0, 213))
    free = out["free"]
    assert out["floor_seen"] is True
    assert free[0] == free[1] == free[2] == 0.0, f"blocked at the bumper: {free}"
    assert free[4:] == [1.0] * 5, f"the centre and the right stay free: {free}"
    # The mirror image closes the right sectors.
    mirrored = nav_of(box(scene(200), 300, 427, 640))["free"]
    assert mirrored[6:] == [0.0] * 3 and mirrored[:5] == [1.0] * 5, mirrored


def test_a_box_further_off_leaves_floor_in_front_of_it():
    # The box stands on the floor but its foot is at row 400: 80 rows of floor (20 small rows) lie
    # between the bumper and it, out of 60 to the horizon = 0.33.
    img = scene(200)
    img[250:400, 250:390] = BOX
    free = nav_of(img)["free"]
    assert 0.28 <= free[4] <= 0.38, free
    assert free[0] == free[8] == 1.0


def test_a_wall_ahead_leaves_little_free_floor_everywhere():
    # The wall comes down to row 440: only the 40 rows at the bumper are floor = 10 of 60 small rows.
    out = nav_of(scene(440))
    assert out["floor_seen"] is True
    assert all(0.1 <= f <= 0.22 for f in out["free"]), out["free"]
    assert max(out["free"]) < 0.25, "below the roam driver's stop line: no forward motion"


def test_a_dark_frame_says_the_floor_is_not_seen():
    dark = scene(200, floor=(8, 7, 6), wall=(10, 10, 10), noise=3)
    out = nav_of(dark)
    assert out["floor_seen"] is False
    assert out["free"] == [0.0] * 9, "nothing is known to be floor; never reported as clear"
    # A bright wall above a pitch-dark floor strip is still blind: the strip is what the model is built on.
    half = scene(200, floor=(5, 5, 5), wall=WALL, noise=2)
    assert nav_of(half)["floor_seen"] is False


def test_one_flat_surface_from_edge_to_edge_says_the_floor_is_not_seen():
    """A covered lens, or the nose against a plain wall: every pixel matches the strip. Without this rule
    that reads "floor to the horizon" and the car drives at the full pace."""
    for colour in (FLOOR, WALL, (128, 128, 128)):
        out = nav_of(scene(0, floor=colour, noise=6))
        assert out["floor_seen"] is False, colour
        assert out["free"] == [0.0] * 9, "never reported as clear"
    assert nav_of(scene(0, floor=FLOOR, noise=0))["floor_seen"] is False
    # A floor with a wall above it is not flat: it is still seen.
    assert nav_of(scene(200))["floor_seen"] is True


def test_a_grey_floor_and_a_grey_wall_of_another_brightness_are_told_apart():
    out = nav_of(scene(360, floor=(90, 90, 90), wall=(215, 215, 215)))
    assert all(0.45 <= f <= 0.55 for f in out["free"]), out["free"]


def test_a_shadow_edge_under_the_car_is_remembered_as_floor_for_a_moment():
    nav = FloorNav()
    light, shade = scene(200, floor=(150, 120, 90)), scene(200, floor=(70, 55, 40))
    nav.update(100.0, light)
    # The car rolls into shade: the strip is now dark floor, the lit floor is still ahead.
    mixed = shade.copy()
    mixed[200:360] = light[200:360]
    assert nav.update(100.6, mixed)["free"] == [1.0] * 9, "the lit floor was the model 0.6 s ago"
    assert FloorNav().update(100.6, mixed)["free"][4] < 1.0, "with no memory the lit floor reads as a thing"


def textured(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(40, 220, size=(H // 16, W // 16, 3))
    return np.repeat(np.repeat(coarse, 16, axis=0), 16, axis=1).astype(np.uint8)


def test_shift_is_the_pixels_the_view_moved_between_two_frames():
    nav, img = FloorNav(), textured()
    assert nav.update(1.0, img)["shift_px"] is None
    same = nav.update(1.1, img)
    assert same["shift_px"] == 0.0 and same["shift_strength"] > 0.9, "a still view is a measured zero"
    # 24 camera pixels sideways = 6 pixels at 160x120.
    moved = nav.update(1.2, np.roll(img, 24, axis=1))
    assert moved["shift_px"] == pytest.approx(6.0, abs=0.5) and abs(moved["shift_dx"]) == 6
    down = nav.update(1.3, np.roll(np.roll(img, 24, axis=1), 12, axis=0))
    assert down["shift_px"] == pytest.approx(3.0, abs=0.5) and abs(down["shift_dy"]) == 3


def test_floor_streaming_past_under_a_still_far_wall_still_counts_as_motion():
    # Driving forward: the far half of the view barely changes, the floor half moves.
    nav, img = FloorNav(), textured(5)
    nav.update(1.0, img)
    after = img.copy()
    after[H // 2:] = np.roll(img[H // 2:], 16, axis=1)
    out = nav.update(1.1, after)
    assert out["shift_px"] is not None and out["shift_px"] >= 3.5, out


def test_an_unrelated_pair_is_not_measured_rather_than_zero():
    nav = FloorNav()
    rng = np.random.default_rng(9)
    nav.update(1.0, rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8))
    out = nav.update(1.1, rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8))
    assert out["shift_px"] is None and out["shift_strength"] < fn.SHIFT_MIN_STRENGTH


def test_other_frame_sizes_and_bad_frames():
    assert nav_of(scene(200)[::2, ::2])["free"] == [1.0] * 9, "320x240"
    odd = np.ascontiguousarray(scene(200)[:450, :600])
    assert nav_of(odd)["floor_seen"] is True, "a size that is not a multiple of 160x120"
    with pytest.raises(ValueError):
        FloorNav().update(1.0, np.zeros((60, 80, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        FloorNav().update(1.0, np.zeros((480, 640), dtype=np.uint8))


def test_latest_is_the_newest_answer_and_a_copy():
    nav = FloorNav()
    assert nav.latest() is None
    nav.update(5.0, scene(200))
    got = nav.latest()
    assert got["ts"] == 5.0 and got["compute_ms"] > 0 and nav.frames == 1
    got["free"] = "changed by a caller"
    assert nav.latest()["free"] == [1.0] * 9


# ------------------------------------------------------------------ the two HTTP routes (app/body_ring.py)
def _ring_service(*, enabled=True, t0=1000.0):
    from app.body_ring import BodyRingService, FrameRing, RingCapture

    class Clock:
        t = t0

        def __call__(self):
            return self.t

        def sleep(self, s):
            self.t += s

    class Cam:
        frames = [scene(200), box(scene(200), 300, 0, 213)]
        n = 0

        def isOpened(self):
            return True

        def read(self):
            self.n += 1
            return True, self.frames[min(self.n - 1, len(self.frames) - 1)]

        def release(self):
            pass

    clock = Clock()
    nav = FloorNav()
    ring = FrameRing(seconds=3.0, fps=10.0)
    cap = RingCapture(ring, lambda: Cam(), fps=10.0, clock=clock, on_frame=nav.update)
    svc = BodyRingService(enabled=enabled, ring=ring, clock=clock, sleep=clock.sleep, capture=cap, nav=nav)
    return svc, cap, clock, nav


def _client(svc):
    from fastapi.testclient import TestClient

    from app.body_ring import create_app

    async def announce(_ptr):
        return None

    return TestClient(create_app(svc, upload=lambda data: "unused", announce=announce))


def test_nav_route_serves_what_the_capture_thread_computed_once_per_frame():
    svc, cap, clock, nav = _ring_service()
    with _client(svc) as c:
        assert c.get("/nav").status_code == 503, "no frame yet: no answer, never a made-up clear floor"
        assert c.get("/frame.jpg").status_code == 503
        assert cap.step() is True
        clock.t += 0.1
        assert cap.step() is True
        assert nav.frames == 2, "computed on the capture thread, once per frame"
        clock.t += 0.05
        for _ in range(3):
            got = c.get("/nav").json()
        assert nav.frames == 2, "a request only reads the kept answer"
        assert set(got) >= {"ts", "frame_age_ms", "free", "shift_px", "floor_seen"}
        assert got["ts"] == pytest.approx(1000.1) and 40 <= got["frame_age_ms"] <= 60
        assert got["floor_seen"] is True and got["free"][:3] == [0.0] * 3 and got["free"][4:] == [1.0] * 5
        # The camera dies: the answer stays, and its age grows. The caller reads old as blind.
        clock.t += 4.0
        assert c.get("/nav").json()["frame_age_ms"] >= 4000
        assert c.get("/health").json()["nav"] is True


def test_frame_jpg_is_the_newest_ring_frame_with_its_time():
    import cv2

    svc, cap, clock, _nav = _ring_service()
    with _client(svc) as c:
        cap.step()
        clock.t += 0.1
        cap.step()
        r = c.get("/frame.jpg")
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        assert float(r.headers["x-frame-ts"]) == pytest.approx(1000.1)
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (480, 640, 3)
        # It is the second frame: the blue box is in the lower left.
        assert abs(int(img[400, 100, 2]) - BOX[2]) < 25 and abs(int(img[400, 500, 0]) - FLOOR[0]) < 25
        assert c.get("/frame.jpg").content == r.content, "encoded once per frame"
        clock.t += 3.0
        assert c.get("/frame.jpg").status_code == 503, "a stale frame is not served as now"


def test_camera_off_by_policy_closes_both_routes():
    svc, _cap, _clock, _nav = _ring_service(enabled=False)
    with _client(svc) as c:
        assert c.get("/nav").status_code == 409 and c.get("/frame.jpg").status_code == 409
        assert c.get("/health").json()["nav"] is False


def test_a_reflex_error_does_not_stop_the_ring():
    svc, cap, _clock, _nav = _ring_service()

    def boom(ts, frame):
        raise RuntimeError("reflex broke")

    cap.on_frame = boom
    assert cap.step() is True and len(svc.ring) == 1
    assert "reflex broke" in cap.on_frame_error
    assert svc.health()["nav_error"] == cap.on_frame_error


def test_compose_publishes_the_body_ring_on_tailscale_only():
    import pathlib

    import yaml

    root = pathlib.Path(__file__).resolve().parents[1]
    svc = yaml.safe_load((root / "docker-compose.yml").read_text())["services"]["orion-body-retina"]
    assert svc["ports"] == ["${ORION_BODY_RETINA_BIND:-100.124.50.72}:8733:8000"]
    env = (root / ".env_example").read_text()
    assert "\nORION_BODY_RETINA_BIND=100.124.50.72\n" in env and "\nORION_BODY_RETINA_FPS=10.0\n" in env
    assert "RETINA_FPS=${ORION_BODY_RETINA_FPS:-10.0}" in svc["environment"]


# ------------------------------------------------------------------ a blurred surface at the nose
def blurred_close_up(noise: int = 4) -> np.ndarray:
    """What the camera gives with its nose against a red box (2026-12-30): soft shades, no edge anywhere, some noise."""
    y, x = np.mgrid[0:H, 0:W]
    soft = 1.0 / (1.0 + np.exp((y - 150 - 0.15 * x) / 45.0))       # a slope over about 200 rows
    img = np.stack([80 + 130 * soft, 12 + 90 * soft, 5 + 80 * soft], axis=2)
    img += np.random.default_rng(1).integers(-noise, noise + 1, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_a_blurred_close_up_is_a_thing_at_the_nose_and_not_open_floor(monkeypatch):
    img = blurred_close_up()
    out = nav_of(img)
    assert out["close_up"] is True and out["floor_seen"] is False and out["free"] == [0.0] * 9
    monkeypatch.setattr(fn, "CLOSE_UP_SHARPEST", 0.0)
    was = nav_of(img)
    assert was["floor_seen"] is True and min(was["free"][3:6]) >= 0.7, "without the rule: open floor, full speed"


@pytest.mark.parametrize("wall", [(230, 230, 225), (180, 150, 120)])
def test_a_bare_room_is_not_a_close_up(wall):
    """Little detail, but one sharp line where the wall meets the floor."""
    out = nav_of(scene(200, wall=wall))
    assert out["close_up"] is False and out["floor_seen"] is True


def test_a_dim_room_is_not_a_close_up(monkeypatch):
    """Every brightness step shrinks with the light, but so does the room: judged by its light it is still sharp."""
    room = scene(200, wall=(190, 170, 150), noise=2).astype(np.float64)
    room[:200] += np.linspace(65, 0, 200)[:, None, None]       # a lamp lights the top of the wall
    dim = (room * 0.3).astype(np.uint8)
    out = nav_of(dim)
    assert out["sharpest"] < fn.CLOSE_UP_SHARPEST and out["close_up"] is False and out["floor_seen"] is True
    monkeypatch.setattr(fn, "CLOSE_UP_SHARE", 99.0)
    assert nav_of(dim)["close_up"] is True, "without the second line this room read as a thing at the nose"


def test_a_dark_or_flat_frame_is_blind_and_not_a_close_up():
    for img in (np.zeros((H, W, 3), dtype=np.uint8), np.full((H, W, 3), 140, dtype=np.uint8)):
        out = nav_of(img)
        assert out["floor_seen"] is False and out["close_up"] is False


def test_a_close_up_teaches_the_floor_model_nothing():
    nav = FloorNav()
    nav.update(100.0, scene(200))
    kept = len(nav._models)
    nav.update(101.0, blurred_close_up())
    assert len(nav._models) == kept, "the thing at the nose must not become floor"
