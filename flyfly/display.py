"""The window: camera view with what the fly sees, plus live neuron activity and commands."""
import math
import numpy as np
import cv2

KEYS = {27: "esc", 32: "space", ord("t"): "t", ord("g"): "g", ord("h"): "h", ord("n"): "n", ord("m"): "m",
        ord("r"): "r", ord("q"): "q", ord("f"): "f", ord("s"): "s", ord("b"): "b"}
HELP = "T take off  G take over  SPACE land  ESC stop  H home  N self-landing  B fruit  M sound  R record  Q quit"

ROWS = [  # (label, left key, right key, max Hz)
    ("IN  fruit (LC10)", "fruit_L", "fruit_R", 80),
    ("IN  obstacle (LPLC1)", "LPLC1_L", "LPLC1_R", 50),
    ("IN  looming (LC4+LPLC2)", "loom_L", "loom_R", 100),
    ("IN  goal steer (PFL3)", "PFL3_L", "PFL3_R", 80),
    ("IN  landing (LPLC4)", "landing_L", "landing_R", 30),
    ("OUT turn (DNa02)", "DNa02_L", "DNa02_R", 150),
    ("OUT obstacle side (DNp06)", "DNp06_L", "DNp06_R", 200),
    ("OUT threat side (DNp04)", "DNp04_L", "DNp04_R", 400),
    ("OUT giant fiber (DNp01)", "GF_L", "GF_R", 400),
    ("OUT jump motor (TTMn)", "TTMn_L", "TTMn_R", 100),
    ("OUT landing (DNp07)", "DNp07_L", "DNp07_R", 200),
]


def _wrap(text, width):
    """Status items (separated by two spaces) packed into lines of at most `width` characters."""
    out = []
    for item in [s.strip() for s in text.split("  ") if s.strip()]:
        if out and len(out[-1]) + 2 + len(item) <= width:
            out[-1] += "  " + item
        else:
            out.append(item)
    return out


class Display:
    def __init__(self, title="flyfly"):
        self.title = title
        self.W, self.H = 1000, 520
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, self.W, self.H)
        self.slider = True
        try:                                         # speed slider: % of the cruising speed in settings.toml
            cv2.createTrackbar("speed %", title, 100, 200, lambda v: None)
        except cv2.error:
            self.slider = False

    def speed(self):
        """The speed slider as a factor (1.0 = the cruising speed in settings.toml)."""
        if not self.slider:
            return 1.0
        try:
            return cv2.getTrackbarPos("speed %", self.title) / 100.0
        except cv2.error:
            return 1.0

    def draw(self, frame, eyes, info, cmd, compute_ms, extra=""):
        return render(frame, eyes, info, cmd, compute_ms, extra, self.W, self.H)

    def show(self, canvas):
        cv2.imshow(self.title, canvas)
        k = cv2.waitKey(1) & 0xFF
        return KEYS.get(k)

    def close(self):
        cv2.destroyWindow(self.title)


def _bar(img, x, y, w, h, frac, col):
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), 1)
    cv2.rectangle(img, (x, y), (x + int(w * float(np.clip(frac, 0, 1))), y + h), col, -1)


def state_text(info):
    st = info["state"] + ("  (alert)" if info.get("alert") else "") + ("  following fruit" if info.get("follow") else "")
    if info.get("home_mode"):
        st += "  HOME" + (" (arrived)" if info.get("home_arrived") else "")
    if info.get("no_video"):
        st += "  NO VIDEO: hovering"
    if info.get("countdown", 0) > 0:
        st = f"TAKEOFF IN {info['countdown']:.0f} s  (SPACE cancels)"
    return st


def render_view(frame, eyes, info, cw=640, ch=480, bg=25, state=True):
    """The camera picture with what the fly noticed drawn on it: fruit, looming meters, state."""
    img = np.full((ch, cw, 3), bg, np.uint8)
    if frame is not None:
        fh, fw = frame.shape[:2]
        sc = min(cw / fw, ch / fh)
        view = cv2.resize(frame, (int(fw * sc), int(fh * sc)))
        img[:view.shape[0], :view.shape[1]] = view
        if eyes is not None:
            f = eyes.get("fruit")
            if f is not None:
                cx, cy, r = f["box"]
                cv2.circle(img, (int(cx * sc), int(cy * sc)), int(r * sc) + 4, (0, 255, 255), 2)
                cv2.putText(img, "FRUIT", (int(cx * sc) - 25, int((cy - r) * sc) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            for i, k in enumerate(("exp_L", "exp_C", "exp_R")):     # looming meters along the bottom
                x0 = int(view.shape[1] * (i / 3)) + 10
                _bar(img, x0, view.shape[0] - 18, int(view.shape[1] / 3) - 20, 10, eyes[k] / 3.0, (0, 140, 255))
            if eyes.get("blank"):
                cv2.putText(img, "BLANK VIEW", (10, view.shape[0] - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if state:
        cv2.putText(img, state_text(info), (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return img


def render(frame, eyes, info, cmd, compute_ms, extra="", W=1000, H=520):
    img = np.full((H, W, 3), 25, np.uint8)
    cw, ch = 640, 480
    img[:ch, :cw] = render_view(frame, eyes, info, cw, ch)
    # right panel: neurons
    x0 = cw + 10
    cv2.putText(img, "fly brain (left | right)", (x0, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    vals = {**info.get("inputs", {}), **info.get("rates", {})}
    for i, (lab, kl, kr, mx) in enumerate(ROWS):
        y = 38 + i * 30
        cv2.putText(img, lab, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
        col = (90, 200, 90) if lab.startswith("IN") else (255, 160, 60)
        _bar(img, x0, y + 4, 160, 9, vals.get(kl, 0) / mx, col)
        _bar(img, x0 + 175, y + 4, 160, 9, vals.get(kr, 0) / mx, col)
    y = 38 + len(ROWS) * 30 + 8
    lines = [f"cmd: fwd {cmd.fwd:+.2f}  right {cmd.right:+.2f}  up {cmd.up:+.2f} m/s  turn {cmd.yaw_rate:+.0f} deg/s",
             f"home: {info['home'][2]:.1f} m away" + ("  (leash)" if info.get("leashed") else ""),
             f"self-landing {'ON' if info.get('self_landing') else 'OFF'}",
             *_wrap(extra, 52),
             f"brain+eyes {compute_ms:.0f} ms per 50 ms step"]
    for j, s in enumerate(lines):
        cv2.putText(img, s, (x0, y + j * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
    # home arrow (top view, drone heading up)
    hx, hy, d = info["home"]
    if d > 0.3:
        cx, cy = W - 40, H - 70
        ang = math.atan2(-hy, -hx) - info.get("psi", 0.0)
        cv2.circle(img, (cx, cy), 22, (80, 80, 80), 1)
        cv2.arrowedLine(img, (cx, cy), (int(cx - 20 * math.sin(ang)), int(cy - 20 * math.cos(ang))), (0, 255, 0), 2)
        cv2.putText(img, "home", (cx - 18, cy + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    cv2.putText(img, HELP, (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    return img
