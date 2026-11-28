"""Measure the camera's horizontal angle of view from the picture itself, while the camera turns on the spot.

Why it matters: without a gyro (DJI Neo) the eyes work out the turning from the picture and need the camera
angle for it. If the angle in settings.toml is too wide, every turn looks like an obstacle on the side the fly
turns to (at 60 deg/s: expansion 1.7/s with 117.6 deg assumed and 100 deg real; the obstacle signal starts at
0.6/s); too narrow, on the other side.

How: when the camera only turns, the picture slides sideways by  f * angle * (1 + (x/f)^2)  (f = focal length
in pixels, x = distance from the middle of the picture). So the edges slide a little more than the middle, and
how much more gives f, and with it the angle - no need to know how fast it turns.

    uv run flyfly neo --camera-angle      (hold the Neo, or let it hover, and turn it slowly on the spot)
"""
import time

import cv2
import numpy as np

FLOW_W = 320


def pair_hfov(prev, g, mask=None, min_texture=12):
    """Two grey pictures (FLOW_W wide) -> horizontal angle in degrees, or None if the camera did not turn enough."""
    h, w = g.shape
    flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 4, 21, 3, 7, 1.5, 0)
    x = (np.arange(w) - (w - 1) / 2)[None, :].repeat(h, 0)
    tex = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    ok = tex > min_texture
    ok[:, :int(0.1 * w)] = ok[:, int(0.9 * w):] = False          # the edges: new scenery, nothing to compare
    ok[:int(0.3 * h)] = ok[int(0.7 * h):] = False                # the formula is for the middle rows
    if mask is not None:
        ok &= mask
    u = flow[..., 0]
    if ok.sum() < 500 or abs(np.median(u[ok])) < 1.5:            # not turning (or nothing to see)
        return None
    if np.abs(flow[..., 1][ok]).mean() > 0.5 * abs(np.median(u[ok])):   # tilting or shaking as much as turning
        return None
    A = np.stack([np.ones(ok.sum()), x[ok] ** 2], 1)
    (a, b), *_ = np.linalg.lstsq(A, u[ok], rcond=None)
    if a * b <= 0:
        return None
    return float(np.degrees(2 * np.arctan((w / 2) / np.sqrt(a / b))))


def small_gray(img, mask=None):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h = int(round(g.shape[0] * FLOW_W / g.shape[1]))
    g = cv2.GaussianBlur(cv2.resize(g, (FLOW_W, h), interpolation=cv2.INTER_AREA), (3, 3), 0)
    m = None
    if mask is not None:
        m = cv2.erode(cv2.resize(mask.astype(np.uint8), (FLOW_W, h), interpolation=cv2.INTER_NEAREST),
                      np.ones((9, 9), np.uint8)) > 0
    return g, m


def measure_hfov(frames, mask=None):
    """Pictures taken while turning on the spot -> (angle in degrees, lower quartile, upper quartile, pairs used),
    or None if there was not enough turning."""
    est, prev = [], None
    for img in frames:
        g, m = small_gray(img, mask)
        if prev is not None:
            v = pair_hfov(prev, g, m)
            if v is not None:
                est.append(v)
        prev = g
    if len(est) < 10:
        return None
    return float(np.median(est)), float(np.percentile(est, 25)), float(np.percentile(est, 75)), len(est)


def main(cfg, serial=None, seconds=40):
    """Mirror the phone, watch the Neo's camera picture and print the measured angle."""
    from .neo import load_layout, scale_layout, vision_crop, vision_mask
    from .phone import Phone
    layout = load_layout()
    phone = Phone(serial=serial, show_touches=False)
    try:
        w, h = phone.size
        if (w, h) != tuple(layout["screen"]):
            layout = scale_layout(layout, w / layout["screen"][0], h / layout["screen"][1])
        x0, y0, x1, y1 = vision_crop(layout)
        mask = vision_mask(layout)
        whole = (x1 - x0) / max(1.0, layout["picture"][2] - layout["picture"][0])   # part of the picture's width used
        print("Hold the Neo (motors off is fine) or let it hover, and turn it slowly on the spot, left and right,\n"
              f"for about half a minute. Things 3 m or more away work best. Measuring for {seconds} s ...", flush=True)
        est, prev, last_t, t0, shown = [], None, None, time.time(), 0
        while time.time() - t0 < seconds:
            screen, ft = phone.latest()
            if screen is None or ft == last_t:
                time.sleep(0.005)
                continue
            last_t = ft
            g, m = small_gray(screen[y0:y1, x0:x1], mask)
            if prev is not None and prev.shape == g.shape:
                v = pair_hfov(prev, g, m)
                if v is not None:
                    est.append(v)
            prev = g
            if len(est) >= shown + 25:
                shown = len(est)
                print(f"  {len(est):4d} measurements, camera angle about {np.median(est):.0f} deg", flush=True)
        if len(est) < 50:
            print("Not enough turning seen. Turn the Neo more (about a quarter turn in 2 s) and try again.")
            return None
        med, lo, hi = np.median(est), np.percentile(est, 25), np.percentile(est, 75)
        full = np.degrees(2 * np.arctan(np.tan(np.radians(med) / 2) / whole))
        print(f"\nCamera angle of the picture the fly sees: {med:.1f} deg (half of the measurements between "
              f"{lo:.1f} and {hi:.1f}).\nsettings.toml now says hfov_deg = {cfg['neo']['hfov_deg']}.")
        if hi - lo > 8:
            print("The measurements disagree a lot: try again with things further away and smoother turning.")
        else:
            print(f"Put this in settings.toml under [neo]:   hfov_deg = {full:.0f}")
        return float(full)
    finally:
        phone.close()
