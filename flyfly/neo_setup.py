"""One-time setup for the DJI Neo: show flyfly where DJI Fly's joysticks and camera picture are,
then check that flyfly can move the joysticks (Neo on the ground, motors OFF).

    uv run flyfly neo --setup
    uv run flyfly neo --test-sticks
"""
import json
import time

import cv2
import numpy as np

from .neo import LAYOUT_FILE, load_layout, stick_positions, vision_crop, vision_mask, LEFT_FINGER, RIGHT_FINGER, BUTTON_FINGER
from .phone import Phone, ACTION_DOWN, ACTION_MOVE, ACTION_UP

STEPS = [
    "1/6  Click the CENTRE of the LEFT joystick",
    "2/6  Click the EDGE of the LEFT joystick (as far as its knob can go)",
    "3/6  Click the CENTRE of the RIGHT joystick",
    "4/6  Click the EDGE of the RIGHT joystick",
    "5/6  Click the TOP-LEFT corner of the camera picture",
    "6/6  Click the BOTTOM-RIGHT corner of the camera picture",
]
WIN = "flyfly - DJI Neo setup"


def _show(img, lines, scale):
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for i, t in enumerate(lines):
        cv2.putText(view, t, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, t, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(WIN, view)
    return cv2.waitKey(30) & 0xFF


class CvScreen:
    """The setup window when run from the terminal (OpenCV). The app (gui.py) has its own with the same
    two parts: show(image, prompt lines) -> key code, and clicks (phone-screen pixels, appended on click)."""

    def __init__(self, phone_width):
        self.scale = min(1.0, 1280 / phone_width)
        self.clicks = []
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, lambda ev, x, y, *a: self.clicks.append((x / self.scale, y / self.scale))
                             if ev == cv2.EVENT_LBUTTONDOWN else None)

    def show(self, img, lines):
        return _show(img, lines, self.scale)

    def close(self):
        cv2.destroyAllWindows()


def draw_layout(img, layout):
    out = img.copy()
    for k in ("left", "right"):
        L = layout[k]
        cv2.circle(out, (int(L["cx"]), int(L["cy"])), int(L["r"]), (0, 255, 0), 2)
        cv2.circle(out, (int(L["cx"]), int(L["cy"])), 4, (0, 255, 0), -1)
    x0, y0, x1, y1 = [int(v) for v in layout["picture"]]
    cv2.rectangle(out, (x0, y0), (x1, y1), (255, 128, 0), 2)
    cx0, cy0, cx1, cy1 = vision_crop(layout)
    cv2.rectangle(out, (cx0, cy0), (cx1, cy1), (0, 0, 255), 2)
    shade = out[cy0:cy1, cx0:cx1]
    shade[~vision_mask(layout)] = (shade[~vision_mask(layout)] * 0.4).astype(np.uint8)   # ignored around the sticks
    for b in layout.get("ignore", []):
        cv2.circle(out, (int(b["cx"]), int(b["cy"])), int(b["r"]), (255, 0, 255), 2)
    from .hud import picture_box                                      # cyan: where flyfly reads DJI Fly's numbers
    for name, label in (("row1", "height"), ("row2", "distance"), ("timer", "timer")):
        x0b, y0b, x1b, y1b = picture_box(layout, name)
        cv2.rectangle(out, (x0b, y0b), (x1b, y1b), (255, 255, 0), 1)
        cv2.putText(out, label, (x0b, max(12, y0b - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
    if layout.get("takeoff"):                                         # yellow: DJI Fly's take-off buttons
        for k in ("button", "hold"):
            x, y = layout["takeoff"][k]
            cv2.circle(out, (int(x), int(y)), 10, (0, 255, 255), -1)
    cv2.putText(out, "the fly looks here (not at the darkened sticks and buttons)", (cx0 + 6, cy0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def _tap(phone, x, y):
    phone.touch(ACTION_DOWN, BUTTON_FINGER, x, y)
    time.sleep(0.12)
    phone.touch(ACTION_UP, BUTTON_FINGER, x, y)


def takeoff_steps(phone, screen, layout):
    """DJI Fly's take-off button (top left) opens a window with a big 'Take Off' button you hold.
    Returns dict(button=[x, y], hold=[x, y]), or None if skipped."""
    clicks = screen.clicks
    clicks.clear()
    tapped = False
    while len(clicks) < 2:
        img, _ = phone.latest()
        view = draw_layout(img, layout)
        for (x, y) in clicks:
            cv2.circle(view, (int(x), int(y)), 10, (0, 255, 255), -1)
        if not clicks:
            lines = ["Take-off (Neo ON THE GROUND): click DJI Fly's TAKE-OFF button (top left, arrow up).",
                     "flyfly then taps it once: that only opens the take-off window.",
                     "S = skip (you will launch the Neo by hand and press G)"]
        else:
            if not tapped:
                _tap(phone, *clicks[0])
                tapped = True
            lines = ["Click the CENTRE of the big 'Take Off' button in the window that opened.",
                     "Do NOT touch it on the phone.   BACKSPACE = undo"]
        k = screen.show(view, lines)
        if k == 27:
            raise SystemExit("setup cancelled")
        if k in (ord("s"), ord("S")) and not clicks:
            return None
        if k == 8 and clicks:
            clicks.pop()
            tapped = False
    to = dict(button=[float(clicks[0][0]), float(clicks[0][1])], hold=[float(clicks[1][0]), float(clicks[1][1])])
    while True:
        img, _ = phone.latest()
        k = screen.show(draw_layout(img, dict(layout, takeoff=to)),
                        ["Now close the take-off window ON THE PHONE (tap outside it).", "Then press ENTER here."])
        if k in (13, 10):
            return to
        if k == 27:
            raise SystemExit("setup cancelled")


def setup(serial=None, screen=None):
    print("Phone: unlocked, landscape, DJI Fly open on the Neo's camera view with the on-screen joysticks visible.\n"
          "Neo: on the ground, motors off (one step marks DJI Fly's take-off button).")
    phone = Phone(serial=serial, show_touches=True)
    w, h = phone.size
    own = screen is None
    screen = screen or CvScreen(w)
    clicks = screen.clicks
    clicks.clear()
    try:
        while len(clicks) < len(STEPS):
            img, _ = phone.latest()
            view = img.copy()
            for (x, y) in clicks:
                cv2.circle(view, (int(x), int(y)), 6, (0, 255, 0), -1)
            k = screen.show(view, [STEPS[len(clicks)], "BACKSPACE = undo last click, ESC = cancel"])
            if k == 27:
                raise SystemExit("setup cancelled")
            if k == 8 and clicks:
                clicks.pop()
        (lc, le, rc, re_, tl, br) = clicks[:6]
        layout = dict(screen=[w, h],
                      left=dict(cx=lc[0], cy=lc[1], r=float(np.hypot(le[0] - lc[0], le[1] - lc[1]))),
                      right=dict(cx=rc[0], cy=rc[1], r=float(np.hypot(re_[0] - rc[0], re_[1] - rc[1]))),
                      picture=[min(tl[0], br[0]), min(tl[1], br[1]), max(tl[0], br[0]), max(tl[1], br[1])],
                      ignore=[])
        # buttons drawn over the camera picture: the red record button would look like a fruit
        r_btn = 0.045 * w
        clicks.clear()
        while True:
            img, _ = phone.latest()
            layout["ignore"] = [dict(cx=x, cy=y, r=r_btn) for (x, y) in clicks]
            k = screen.show(draw_layout(img, layout), ["Click every DJI Fly button inside the camera picture the fly should",
                                                       "ignore - surely the red RECORD button (purple = ignored).",
                                                       "ENTER = done, BACKSPACE = undo"])
            if k in (13, 10):
                break
            if k == 27:
                raise SystemExit("setup cancelled")
            if k == 8 and clicks:
                clicks.pop()
        layout["takeoff"] = takeoff_steps(phone, screen, layout)
        while True:
            img, _ = phone.latest()
            k = screen.show(draw_layout(img, layout), ["Green = joysticks, blue = camera picture, red = what the fly will see,",
                                                       "cyan = where flyfly reads DJI Fly's height, distance and timer.",
                                                       "ENTER = save,  R = start again"])
            if k in (13, 10):
                break
            if k in (ord("r"), ord("R")):
                phone.close()
                if own:
                    screen.close()
                return setup(serial, None if own else screen)
        with open(LAYOUT_FILE, "w") as f:
            json.dump(layout, f, indent=1)
        print("saved", LAYOUT_FILE, "\nNext: the stick test (Neo on the ground, motors OFF)")
    finally:
        if own:
            screen.close()
        phone.close()


def test_sticks(cfg, serial=None, screen=None):
    """Move each joystick a little in each direction while you watch DJI Fly's knobs. Motors must be OFF:
    DJI drones do not start their motors from these moves, but keep your hands near the phone."""
    layout = load_layout()
    phone = Phone(serial=serial, show_touches=True, log_level="verbose")   # verbose: also says why a touch was ignored
    mode = cfg["neo"]["stick_mode"]
    vals = [(0, .5, 0, 0), (0, -.5, 0, 0), (-.5, 0, 0, 0), (.5, 0, 0, 0), (0, 0, 0, .5), (0, 0, 0, -.5), (0, 0, -.5, 0), (0, 0, .5, 0)]
    what = ["climb", "descend", "turn left", "turn right", "forward", "back", "sideways left", "sideways right"]
    where2 = ["left stick UP", "left stick DOWN", "left stick LEFT", "left stick RIGHT",
              "right stick UP", "right stick DOWN", "right stick LEFT", "right stick RIGHT"]
    where1 = ["right stick UP", "right stick DOWN", "left stick LEFT", "left stick RIGHT",
              "left stick UP", "left stick DOWN", "right stick LEFT", "right stick RIGHT"]
    where = where2 if mode == 2 else where1
    moves = [(f"{where[i]} ({what[i]})", vals[i]) for i in range(8)]
    w, h = phone.size
    own = screen is None
    screen = screen or CvScreen(w)
    L, R = layout["left"], layout["right"]
    try:
        phone.touch(ACTION_DOWN, LEFT_FINGER, L["cx"], L["cy"])
        phone.touch(ACTION_DOWN, RIGHT_FINGER, R["cx"], R["cy"])
        for name, (yaw, thr, roll, pitch) in moves:
            t0 = time.time()
            while time.time() - t0 < 1.5:
                (lx, ly), (rx, ry) = stick_positions(layout, yaw, thr, roll, pitch, mode)
                phone.touch(ACTION_MOVE, LEFT_FINGER, lx, ly)
                phone.touch(ACTION_MOVE, RIGHT_FINGER, rx, ry)
                img, _ = phone.latest()
                lines = ["Motors OFF! Watch DJI Fly's joystick knobs:", "now: " + name, "ESC = stop"]
                if phone.touch_error:
                    lines += ["PHONE REFUSED THE TOUCHES - see the terminal"]
                if screen.show(draw_layout(img, layout), lines) == 27:
                    return
            for i in range(10):                       # back to the middle between moves
                (lx, ly), (rx, ry) = stick_positions(layout, 0, 0, 0, 0, mode)
                phone.touch(ACTION_MOVE, LEFT_FINGER, lx, ly)
                phone.touch(ACTION_MOVE, RIGHT_FINGER, rx, ry)
                img, _ = phone.latest()
                screen.show(draw_layout(img, layout), ["Motors OFF! Watch DJI Fly's joystick knobs:", "now: centre"])
        if phone.touch_error:
            print("\n" + phone.touch_error)
        print("\nDid each knob move the way the text said? If yes, you are ready to fly.")
        print("If not, what did the phone show while flyfly was touching?")
        print("  - no white dots at all: the touches do not reach the phone. Turn on 'USB debugging (Security\n"
              "    settings)' in Developer options if your phone has it, restart the phone, try again.")
        print("  - white dots, but not on the knobs: run  uv run flyfly neo --setup  again.")
        print("  - white dots on the knobs, knobs do not move: make sure the on-screen joysticks are showing\n"
              "    (joystick icon, bottom left of the camera view), then try again.")
        print("  - knobs move the wrong way: run --setup again, and check stick_mode in settings.toml.")
    finally:
        phone.touch(ACTION_UP, LEFT_FINGER, L["cx"], L["cy"])
        phone.touch(ACTION_UP, RIGHT_FINGER, R["cx"], R["cy"])
        if own:
            screen.close()
        phone.close()
