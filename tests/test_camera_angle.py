"""The camera's angle of view measured from pictures taken while turning on the spot (flyfly/camera_angle.py),
and what a wrong angle does to the eyes (why it has to be right on the Neo, which has no gyro)."""
import cv2
import numpy as np
import pytest

from flyfly import config
from flyfly.camera_angle import measure_hfov
from flyfly.eyes import Eyes

W, H = 640, 360


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    big = cv2.GaussianBlur(rng.integers(0, 255, (H * 3, W * 6), np.uint8), (0, 0), 3)
    big = cv2.normalize(big, None, 0, 255, cv2.NORM_MINMAX)
    for _ in range(400):                                     # trunks and blobs
        x, y = int(rng.integers(0, W * 6)), int(rng.integers(0, H * 3))
        cv2.rectangle(big, (x, y), (x + int(rng.integers(8, 60)), y + int(rng.integers(20, 300))),
                      int(rng.integers(0, 255)), -1)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


def _view(big, yaw, hfov_deg):
    """A far scene seen by a camera with this angle of view, turned by yaw (rad, + = right)."""
    f = (W / 2) / np.tan(np.radians(hfov_deg) / 2)
    X, Y = np.meshgrid((np.arange(W) - (W - 1) / 2) / f, (np.arange(H) - (H - 1) / 2) / f)
    px = ((np.arctan(X) + yaw) / (2 * np.pi) * big.shape[1] + big.shape[1] / 2).astype(np.float32)
    py = (Y / np.sqrt(1 + X * X) * (big.shape[1] / (2 * np.pi)) + big.shape[0] / 2).astype(np.float32)
    return cv2.remap(big, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


@pytest.mark.parametrize("true_deg", [82.6, 100.0, 117.6])
def test_camera_angle_is_measured_from_a_turn(true_deg):
    big = _scene()
    frames = [_view(big, np.radians(45) * 0.05 * k, true_deg) for k in range(30)]
    angle, lo, hi, n = measure_hfov(frames)
    assert abs(angle - true_deg) < 1.5 and n >= 20


def test_no_turning_gives_no_measurement():
    big = _scene()
    assert measure_hfov([_view(big, 0.0, 100.0) for _ in range(15)]) is None


def _turning_eyes(assumed_deg, true_deg=100.0, rate_dps=60):
    big = _scene()
    eyes = Eyes(config.load(), assumed_deg)
    eyes.fruit_search = False
    out = []
    for k in range(30):
        r = eyes(_view(big, np.radians(rate_dps) * 0.05 * k, true_deg), 0.05, None)    # no gyro: like the Neo
        if k > 8:
            out.append((r["exp_L"], r["exp_R"], np.degrees(eyes.yaw_rate_seen)))
    return np.mean(out, 0)


def test_right_camera_angle_turning_is_not_an_obstacle():
    left, right, seen = _turning_eyes(100.0)
    assert abs(seen - 60) < 2
    assert max(left, right) < 0.4                             # below the obstacle threshold (0.6 /s)


def test_too_wide_camera_angle_fakes_an_obstacle_on_the_turning_side():
    left, right, seen = _turning_eyes(117.6)                  # DJI's corner-to-corner figure used as the width
    assert right > 1.2 and left < 0.2 and seen > 64           # a phantom obstacle on the right, turn over-estimated


def test_joystick_drawings_do_not_fake_an_obstacle_when_turning():
    """DJI Fly draws the joysticks over the picture. They are masked, and a margin around them keeps their
    standing-still edges out of the optic flow (with 5 px the worst false expansion was 0.97 /s at 60 deg/s)."""
    big = _scene()
    m = np.ones((H, W), np.uint8)
    for cx in (90, W - 90):
        cv2.circle(m, (cx, H - 90), int(1.35 * 60 + 10), 0, -1)
    eyes = Eyes(config.load(), 100.0, m > 0)
    eyes.fruit_search = False
    worst = 0.0
    for k in range(40):
        img = _view(big, np.radians(60) * 0.05 * k, 100.0)
        for cx in (90, W - 90):
            cv2.circle(img, (cx, H - 90), 60, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.circle(img, (cx, H - 90), 22, (255, 255, 255), -1, cv2.LINE_AA)
        r = eyes(img, 0.05, None)
        if k > 8:
            worst = max(worst, r["exp_L"], r["exp_R"])
    assert worst < 0.4


def test_camera_angle_tool_with_a_pretend_phone(monkeypatch, capsys):
    """flyfly neo --camera-angle: the phone screen (camera picture inside, joysticks masked) while the Neo is
    turned on the spot -> prints the value for settings.toml."""
    from flyfly import camera_angle, neo, phone
    big = _scene(3)
    sw, sh = 800, 400                                       # phone screen; camera picture 640 x 360 inside it
    layout = dict(screen=[sw, sh], left=dict(cx=150, cy=330, r=40), right=dict(cx=650, cy=330, r=40),
                  picture=[80, 20, 720, 380], ignore=[])

    class TurningPhone:
        def __init__(self, **kw):
            self.size, self.k = (sw, sh), 0

        def latest(self):
            self.k += 1
            screen = np.zeros((sh, sw, 3), np.uint8)
            screen[20:380, 80:720] = _view(big, np.radians(2.0) * self.k, 100.0)
            return screen, float(self.k)

        def close(self):
            pass
    monkeypatch.setattr(neo, "load_layout", lambda: layout)
    monkeypatch.setattr(phone, "Phone", TurningPhone)
    cfg = config.load()
    got = camera_angle.main(cfg, seconds=4)
    out = capsys.readouterr().out
    assert got is not None and abs(got - 100.0) < 3 and "hfov_deg = 10" in out
