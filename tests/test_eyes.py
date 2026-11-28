import numpy as np
import cv2
from flyfly.config import load
from flyfly.eyes import Eyes

W, H, FOV = 320, 240, 82.6
F = (W / 2) / np.tan(np.radians(FOV) / 2)
RNG = np.random.default_rng(0)
TEX = cv2.GaussianBlur(cv2.resize((RNG.random((200, 200)) * 255).astype(np.uint8), (2000, 2000),
                                  interpolation=cv2.INTER_NEAREST), (0, 0), 3)
PANO = cv2.GaussianBlur(cv2.resize((RNG.random((36, 120)) * 255).astype(np.uint8), (3600, 1000),
                                   interpolation=cv2.INTER_NEAREST), (0, 0), 3)


def wall(dist):
    xs = (np.arange(W) - (W - 1) / 2) / F
    ys = (np.arange(H) - (H - 1) / 2) / F
    X, Y = np.meshgrid(xs, ys)
    px = np.clip((dist * X * 100 + 1000).astype(int), 0, 1999)
    py = np.clip((dist * Y * 100 + 1000).astype(int), 0, 1999)
    return cv2.cvtColor(TEX[py, px], cv2.COLOR_GRAY2BGR)


def panorama(yaw):
    xs = (np.arange(W) - (W - 1) / 2) / F
    ys = (np.arange(H) - (H - 1) / 2) / F
    X, Y = np.meshgrid(xs, ys)
    az = np.arctan(X) + yaw + np.pi
    el = Y / np.sqrt(1 + X * X)
    col = ((az % (2 * np.pi)) / (2 * np.pi) * 3600).astype(int) % 3600
    row = np.clip((el * 500 + 500).astype(int), 0, 999)
    return cv2.cvtColor(PANO[row, col], cv2.COLOR_GRAY2BGR)


def test_approach_measures_time_to_contact():
    e = Eyes(load(), FOV)
    for k in range(30):
        d = 3.0 - 0.05 * k
        out = e(wall(d), 0.05)
    assert abs(out["exp_C"] - 2 / d) < 0.25 * (2 / d)


def test_turning_is_not_looming():
    e = Eyes(load(), FOV)
    mx = 0
    for k in range(30):
        out = e(panorama(np.radians(120) * k * 0.05), 0.05, yaw_rate=np.radians(120))
        if k > 2:
            mx = max(mx, out["exp_L"], out["exp_C"], out["exp_R"])
    assert mx < 0.4


def test_red_ball_found_and_red_bar_ignored():
    e = Eyes(load(), FOV)
    for _ in range(12):
        img = wall(3.0)
        cv2.circle(img, (80, 120), 14, (30, 30, 220), -1)
        cv2.rectangle(img, (230, 100), (290, 110), (30, 30, 220), -1)
        out = e(img, 0.05)
    assert out["fruit"] is not None and out["fruit"]["x"] < -0.3


def test_ball_must_be_seen_for_a_moment():
    e = Eyes(load(), FOV)
    img = wall(3.0)
    cv2.circle(img, (160, 120), 14, (30, 30, 220), -1)
    assert e(img, 0.05)["fruit"] is None          # one frame is not enough


def test_visual_gyro_when_no_gyro():
    """No gyro (DJI Neo, hand-held webcam): turning is measured from the image and removed."""
    e = Eyes(load(), FOV)
    mx, seen = 0, []
    for k in range(30):
        out = e(panorama(np.radians(90) * k * 0.05), 0.05, yaw_rate=None)
        if k > 2:
            mx = max(mx, out["exp_L"], out["exp_C"], out["exp_R"])
            seen.append(e.yaw_rate_seen)
    assert abs(np.degrees(np.median(seen)) - 90) < 15        # measured turn rate ~ 90 deg/s
    assert mx < 0.6


def test_ignored_button_is_not_a_fruit():
    """DJI Fly's red record button (masked in setup) must not be followed; a real red ball still is."""
    mask = np.ones((240, 320), bool)
    cv2.circle(mask.view(np.uint8), (290, 120), 30, 0, -1)
    e = Eyes(load(), FOV, mask=mask)
    for _ in range(12):
        img = wall(3.0)
        cv2.circle(img, (290, 120), 14, (30, 30, 220), -1)      # the record button
        out = e(img, 0.05)
    assert out["fruit"] is None
    for _ in range(12):
        img = wall(3.0)
        cv2.circle(img, (290, 120), 14, (30, 30, 220), -1)
        cv2.circle(img, (80, 120), 14, (30, 30, 220), -1)       # a real ball
        out = e(img, 0.05)
    assert out["fruit"] is not None and out["fruit"]["x"] < -0.3
