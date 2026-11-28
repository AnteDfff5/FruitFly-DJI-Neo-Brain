"""DJI Neo, flown through the DJI Fly app on an Android phone.

DJI has no developer kit for the Neo, so flyfly does what your thumbs would do: it watches the DJI
Fly screen (mirrored to the laptop over USB, phone.py) and moves DJI Fly's two on-screen joysticks
with simulated fingers. The fly brain, eyes and nerve cord are the same as for every other drone.

What DJI Fly does not tell flyfly directly: height, heading, speed, distance. So:
  - turning is measured from the camera image (visual gyro in eyes.py), and the heading is added up from it,
  - height, climb speed, distance from home and speed are read from the numbers DJI Fly prints on the screen
    (hud.py; it learns DJI's digits from the flight timer during the first 10-20 s of flight). Until then,
    or when they cannot be read, height and the way home are added up from flyfly's own commands (rough),
  - DJI Fly's own safety still works (low battery, signal loss -> it hovers / lands).

Ground or air? DJI Fly shows its on-screen joysticks only while the Neo flies, so flyfly looks for them (then
DJI Fly's height read-out, then the take-off button's arrow). It never trusts its own bookkeeping alone: DJI Fly
can land the Neo by itself (stuck, low battery) or you can land it with the phone.

T (Neo on the ground): flyfly taps DJI Fly's take-off button and holds the big "Take Off" button in the
window that opens, waits for the climb, and checks that DJI Fly now shows it flying (else it tries once more,
then tells you). Then the fly takes over. G: you launched it yourself (palm), flyfly just takes the sticks.
SPACE (or the fly deciding to land) uses the same button (it is the land button in flight), but only when the
screen shows the Neo flying: on the ground that button would take off. Not sure: it holds the throttle stick
down instead (lands it in the air, does nothing on the ground).
Touch the phone yourself and flyfly lets go; 1 s after you let go it takes the sticks back.
ESC lets go of both sticks at once: the Neo hovers and you fly it with the phone again.
"""
import json
import math
import os
import time

import cv2
import numpy as np

from .hud import HudFilter, HudReader, text_mask
from .phone import Phone, ACTION_DOWN, ACTION_MOVE, ACTION_UP

LAYOUT_FILE = os.path.join(os.path.dirname(__file__), "..", "neo_layout.json")
LEFT_FINGER, RIGHT_FINGER, BUTTON_FINGER = 11, 12, 13
STICK_LABEL_SHARE = 0.008     # a side of a joystick "shows DJI Fly's labels" above this share of white pixels
LANDED_AFTER_S = 1.5          # DJI Fly shows the Neo on the ground this long while flyfly flies it: it has landed
FROZEN_AFTER_S = 0.8          # DJI Fly's camera picture has not changed this long (weak Wi-Fi): the fly hovers
WINDOW_WAIT_S = 4.0           # after tapping DJI Fly's take-off/land button, wait at most this long for its window


def picture_change(prev, g, use):
    """Share of the patterned parts of the camera picture that changed between two grey pictures (None: too
    plain to tell, a white wall say). A live camera always changes a little (noise, drift); DJI Fly's picture
    frozen by a weak Wi-Fi link does not, while the rest of the phone screen keeps updating."""
    grad = cv2.morphologyEx(prev, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    patterned = use & (grad > 20)
    if patterned.sum() < 200:
        return None
    return float((np.abs(g.astype(np.int16) - prev.astype(np.int16))[patterned] > 2).mean())


def sticks_shown(screen, layout, fingers=()):
    """Does DJI Fly show its on-screen joysticks? It shows them only while the Neo flies (on the ground, motors
    off, they are hidden). Looks for the white arrows and words (Up, Down, Rotate, Forward, ...) on 4 sides of
    each stick, leaving out flyfly's own finger dots. On real DJI Fly screenshots: in flight every side has
    2-3.5 % white pixels, on the ground 0 (one side 3 % where the height read-out reaches into it).
    True: 3/4 or more of the sides show them, False: 1/4 or fewer, None: cannot tell."""
    if screen is None:
        return None
    H, W = screen.shape[:2]
    on = n = 0
    for k in ("left", "right"):
        L = layout[k]
        cx, cy, R = L["cx"], L["cy"], L["r"]
        x0, y0, x1, y1 = max(0, int(cx - R)), max(0, int(cy - R)), min(W, int(cx + R) + 1), min(H, int(cy + R) + 1)
        if x1 - x0 < 10 or y1 - y0 < 10:
            continue
        white = text_mask(screen[y0:y1, x0:x1])
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx - cx, yy - cy
        d = np.hypot(dx, dy)
        use = (d > 0.3 * R) & (d < 0.95 * R)                     # the labels, not the knob in the middle
        for fx, fy in fingers:
            use &= np.hypot(xx - fx, yy - fy) > 0.3 * R          # flyfly's own touches show as white dots
        ang = np.degrees(np.arctan2(dy, dx))
        for a in (-90, 0, 90, 180):                              # up, right, down, left
            side = use & (np.abs((ang - a + 180) % 360 - 180) < 30)
            if side.sum() < 30:
                continue
            n += 1
            on += white[side].mean() >= STICK_LABEL_SHARE
    if n < 4:
        return None
    if on >= 0.75 * n:
        return True
    if on <= 0.25 * n:
        return False
    return None


def stick_value(v, full, deadzone):
    """Command (m/s or deg/s) -> stick deflection -1..1. Small commands are lifted past the dead zone."""
    f = float(np.clip(v / full, -1.0, 1.0))
    if abs(f) < 0.005:
        return 0.0
    return math.copysign(deadzone + (1 - deadzone) * abs(f), f)


def sticks_for(cmd, nc):
    """Command -> (yaw, throttle, roll, pitch), each -1..1 (+ = right, up, right, forward)."""
    dz = nc["deadzone"]
    return (stick_value(cmd.yaw_rate, nc["full_stick_yaw_dps"], dz),
            stick_value(cmd.up, nc["full_stick_up_mps"], dz),
            stick_value(cmd.right, nc["full_stick_mps"], dz),
            stick_value(cmd.fwd, nc["full_stick_mps"], dz))


def stick_positions(layout, yaw, throttle, roll, pitch, mode=2):
    """Screen pixels for the two fingers. Mode 2 (DJI default): left = throttle + yaw, right = pitch + roll.
    Mode 1: left = pitch + yaw, right = throttle + roll."""
    L, R = layout["left"], layout["right"]
    left_v, right_v = (throttle, pitch) if mode == 2 else (pitch, throttle)
    lx, ly = L["cx"] + yaw * L["r"], L["cy"] - left_v * L["r"]          # screen y grows downwards
    rx, ry = R["cx"] + roll * R["r"], R["cy"] - right_v * R["r"]
    return (lx, ly), (rx, ry)


def draw_dji_sticks(img, layout, ring=True):
    """Draw joysticks like DJI Fly does in flight (grey ring, white arrows and words on 4 sides): for the pretend
    phone (tools/neo_in_sim.py) and the tests. The real DJI Fly hides them on the ground."""
    for k in ("left", "right"):
        L = layout[k]
        cx, cy, r = int(L["cx"]), int(L["cy"]), L["r"]
        if ring:
            cv2.circle(img, (cx, cy), int(r), (150, 150, 150), 1, cv2.LINE_AA)
        a = max(3, int(0.09 * r))
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            x, y = cx + dx * 0.7 * r, cy + dy * 0.7 * r                       # the arrow
            tip, base = (x + dx * a, y + dy * a), np.array([x - dx * a, y - dy * a])
            side = np.array([-dy, dx]) * a
            cv2.fillPoly(img, [np.array([tip, base + side, base - side], np.int32)], (255, 255, 255), cv2.LINE_AA)
            tx, ty = int(cx + dx * 0.45 * r - 0.12 * r), int(cy + dy * 0.45 * r + 0.05 * r)   # the word
            cv2.putText(img, "Up", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, max(0.25, r / 220), (255, 255, 255), 1, cv2.LINE_AA)
    return img


def load_layout(path=LAYOUT_FILE):
    if not os.path.exists(path):
        raise SystemExit("No joystick layout yet. Run first:  uv run flyfly neo --setup")
    return json.load(open(path))


class NeoBody:
    realtime = True

    def __init__(self, cfg, phone=None, layout=None, serial=None):
        self.nc = cfg["neo"]
        # white dots show where flyfly presses (on the sticks, which the fly ignores); watch_user: your fingers
        self.phone = phone or Phone(serial=serial, show_touches=True, watch_user=True)
        self.layout = layout or load_layout()
        w, h = self.phone.size
        lw, lh = self.layout["screen"]
        if (w, h) != (lw, lh):                        # mirror resolution changed: rescale the layout
            self.layout = scale_layout(self.layout, w / lw, h / lh)
        self.crop = vision_crop(self.layout)
        self.vision_mask = vision_mask(self.layout)
        frac = (self.crop[2] - self.crop[0]) / max(1.0, self.layout["picture"][2] - self.layout["picture"][0])
        self.hfov_deg = math.degrees(2 * math.atan(frac * math.tan(math.radians(self.nc["hfov_deg"]) / 2)))
        self.down = False
        self.seq, self.seq_end, self.button_at = [], None, None   # take-off / landing with DJI Fly's buttons
        self.seq_what = "takeoff"
        self.user_has_sticks = False                 # you touched the phone: flyfly lets go until you stop
        self.flying = False
        self.in_air = False                          # as far as flyfly knows (it stays True after ESC: the Neo hovers)
        self.land_until = None
        self.yaw = 0.0
        self.height = self.nc["start_height"]
        self.cmd_yaw = 0.0
        self.visual_heading = False                  # the heading comes from the picture (turned()), not from commands
        # DJI Fly's read-out (hud.py): height, distance from home...
        self.hud = HudReader(self.layout) if self.nc.get("read_screen", True) else None
        self.hud_filter = HudFilter()
        self._hud_frame, self._hud_last = None, -1.0
        self.icons = {}                              # DJI Fly's take-off/land button: what it looks like on the ground / in the air
        self._finger_xy = []                         # where flyfly's stick fingers are (white dots on the screen)
        self._screen = None                          # the screen as last seen (sense)
        self._window_wait, self._window_since, self._before = None, None, None   # DJI Fly's take-off/land window
        self._pic_prev, self._pic_use, self._pic_moved_t, self._pic_last_change = None, None, None, 1.0
        self.video_frozen = False                    # DJI Fly's camera picture stands still (weak Wi-Fi)
        self._stick_votes = []                       # last 3 looks: does DJI Fly show its joysticks (= flying)?
        self._said_state = None
        self._ground_since = None
        self._takeoff_tries = 0
        self.takeoff_failed = False                  # told to the nerve cord once (sense)
        self.landed_itself = False
        self.t0 = self.now()

    def now(self):
        """The clock for timing button presses and adding up commands (the simulator test uses its own)."""
        return time.time()

    # -------------------------------------------------------------- fingers
    def _fingers(self, yaw, throttle, roll, pitch):
        (lx, ly), (rx, ry) = stick_positions(self.layout, yaw, throttle, roll, pitch, self.nc["stick_mode"])
        if not self.down:
            L, R = self.layout["left"], self.layout["right"]
            self.phone.touch(ACTION_DOWN, LEFT_FINGER, L["cx"], L["cy"])
            self.phone.touch(ACTION_DOWN, RIGHT_FINGER, R["cx"], R["cy"])
            self.down = True
        self.phone.touch(ACTION_MOVE, LEFT_FINGER, lx, ly)
        self.phone.touch(ACTION_MOVE, RIGHT_FINGER, rx, ry)
        self._finger_xy = [(lx, ly), (rx, ry)]

    def _press(self, action, x, y):
        self.phone.touch(action, BUTTON_FINGER, x, y)
        self.button_at = (x, y) if action == ACTION_DOWN else None

    def _start_buttons(self, what):
        """DJI Fly's take-off/land button (top left; it shows take-off on the ground, land in flight), then, once
        the window it opens is on the screen, press and hold the big button in it. what: 'takeoff' or 'land'.
        (It used to press 1.5 s after the tap whether the window was there or not: when the window came later the
        press started on the picture, Android does not move a press onto a button that appears under it, and the
        take-off sometimes did not happen.)"""
        bx, by = self.layout["takeoff"]["button"]
        t = self.now()
        self._before = self._hold_area()
        self._window_since = None
        if self._window_open(need_change=False):   # still open (an earlier try): a tap would close it
            self.seq, self._window_wait, self._before = [], (t, t + WINDOW_WAIT_S), None
        else:
            self.seq, self._window_wait = [(t, ACTION_DOWN, bx, by), (t + 0.15, ACTION_UP, bx, by)], (t + 0.4, t + WINDOW_WAIT_S)
        self.seq_end, self.seq_what = t + WINDOW_WAIT_S + self.nc["takeoff_hold_s"] + 10.0, what   # set again at the hold
        print(("Taking off" if what == "takeoff" else "Landing") + " with DJI Fly's button (ESC cancels)...", flush=True)

    def _hold_area(self):
        """The screen around the big button of DJI Fly's take-off/land window (None: no screen yet)."""
        sc = self._last_screen()
        if sc is None:
            return None
        x, y = self.layout["takeoff"]["hold"]
        r = max(8, int(0.04 * (self.layout["picture"][2] - self.layout["picture"][0])))
        c = sc[max(0, int(y) - r):int(y) + r, max(0, int(x) - r):int(x) + r]
        return c.copy() if c.size else None

    def _window_open(self, need_change=True):
        """Is DJI Fly's take-off/land window on the screen? Its big round button is colourless grey with a white
        arrow and words; the camera picture there has colour (real screenshot: saturation 5 against 200, white
        pixels 6 % against 0). need_change: and the place looks different from before the tap."""
        c = self._hold_area()
        if c is None:
            return False
        if cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1].mean() >= 40 or text_mask(c).mean() < 0.01:
            return False
        b = getattr(self, "_before", None)
        if need_change and b is not None and b.shape == c.shape:
            return np.abs(c.astype(np.int16) - b.astype(np.int16)).mean() > 12
        return True

    def _run_buttons(self, now):
        while self.seq and self.seq[0][0] <= now:
            _, a, x, y = self.seq.pop(0)
            self._press(a, x, y)
        if not self.seq and self._window_wait is not None:          # tapped: wait for the window, then hold
            look_from, give_up = self._window_wait
            if now < look_from:
                return
            if self._window_open():
                self._window_since = self._window_since if self._window_since is not None else now
            else:
                self._window_since = None
            seen = self._window_since is not None and now - self._window_since >= 0.25    # (its animation is over)
            if not seen and now < give_up:
                return
            if not seen:
                print("flyfly did not see DJI Fly's take-off/land window open: pressing where its button should be.",
                      flush=True)
            hx, hy = self.layout["takeoff"]["hold"]
            hold = self.nc["takeoff_hold_s"]
            wait = self.nc["takeoff_wait_s"] if self.seq_what == "takeoff" else self.nc["land_wait_s"]
            self._window_wait = None
            self.seq = [(now, ACTION_DOWN, hx, hy), (now + hold, ACTION_UP, hx, hy)]
            self.seq_end = now + hold + wait
            self._run_buttons(now)
            return
        if not self.seq and self.seq_end is not None and now >= self.seq_end:
            self.seq_end = None
            st = self.screen_state()
            if self.seq_what == "takeoff":
                if st == "ground":                    # DJI Fly still shows it on the ground: it did not take off
                    if self._takeoff_tries < 1:
                        self._takeoff_tries += 1
                        print("DJI Fly still shows the Neo on the ground: pressing its take-off button once more.",
                              flush=True)
                        self._start_buttons("takeoff")
                        return
                    self.takeoff_failed = True
                    print("The Neo did not take off: DJI Fly still shows it on the ground. Look at DJI Fly (a warning "
                          "window? the take-off window still open?), then press T again, or take off with the phone "
                          "and press G.", flush=True)
                    return
                if st == "air":
                    self._remember_icon("air")
                self._take_over(self.nc["takeoff_height"])          # it has climbed: take the sticks
            else:
                if st == "air":                       # still flying after DJI Fly's land button: throttle down instead
                    print("DJI Fly still shows the Neo in the air: landing with the throttle stick held down.", flush=True)
                    self.land_until = now + self.nc["land_hold_s"]
                    return
                self.flying, self.in_air, self.height = False, False, 0.0   # landed (DJI Fly stops the motors)
                if st == "ground":
                    self._remember_icon("ground")

    def _last_screen(self):
        """The screen flyfly last looked at (sense). Not a new look: the pretend phone of the simulator test
        moves the simulation one step per look."""
        if self._screen is None and self.layout.get("takeoff"):
            self._screen = self.phone.latest()[0]
        return self._screen

    def _button_icon(self, screen):
        """DJI Fly's take-off/land button as a small black-and-white picture (arrow up on the ground, down in the air)."""
        to = self.layout.get("takeoff")
        if screen is None or not to:
            return None
        x, y = to["button"]
        r = max(6, int(0.028 * (self.layout["picture"][2] - self.layout["picture"][0])))
        h, w = screen.shape[:2]
        c = screen[max(0, int(y) - r):min(h, int(y) + r), max(0, int(x) - r):min(w, int(x) + r)]
        if c.size == 0:
            return None
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] > 190) & (hsv[..., 1] < 80)).astype(np.float32)
        return cv2.resize(m, (24, 24), interpolation=cv2.INTER_AREA).ravel()

    def _remember_icon(self, where):
        """After a take-off (air) or a landing (ground) flyfly knows what the button shows: keep a picture of it."""
        icon = self._button_icon(self._last_screen())
        if icon is not None and icon.sum() > 3:
            self.icons[where] = icon

    def _watch_picture(self, frame, now):
        """Is DJI Fly's camera picture still moving? Compared on each new mirrored screen, at half size, without the
        joysticks, the marked buttons and the read-out rows at the bottom (they change by themselves)."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[::2, ::2]
        if self._pic_use is None or self._pic_use.shape != g.shape:
            use = self.vision_mask[::2, ::2][:g.shape[0], :g.shape[1]].copy()
            y0, y1 = self.crop[1], self.crop[3]
            bottom = int((self.layout["picture"][1] + 0.84 * (self.layout["picture"][3] - self.layout["picture"][1]) - y0) / 2)
            use[max(0, bottom):] = False
            self._pic_use, self._pic_prev, self._pic_moved_t = use, None, now
        if self._pic_moved_t is None:
            self._pic_moved_t = now
        prev, self._pic_prev = self._pic_prev, g
        if prev is None:
            return
        c = picture_change(prev, g, self._pic_use)
        if c is None or (c > 0.01 and self._pic_last_change > 0.01):     # moving (twice in a row: not a blip)
            self._pic_moved_t = now
        self._pic_last_change = 1.0 if c is None else c
        frozen = self.flying and now - self._pic_moved_t > FROZEN_AFTER_S
        if frozen != self.video_frozen:
            print("DJI Fly's camera picture froze (weak Wi-Fi?): the fly hovers until it moves again." if frozen
                  else "DJI Fly's camera picture moves again.", flush=True)
            self.video_frozen = frozen

    def _sticks_seen(self):
        """DJI Fly's joysticks over the last 3 looks (5 a second): True shown, False hidden, None not sure."""
        v = self._stick_votes
        if v.count(True) >= 2:
            return True
        if v.count(False) >= 2:
            return False
        return None

    def screen_state(self):
        """'air', 'ground' or None (cannot tell), from what DJI Fly shows: its joysticks (only in flight), else its
        height read-out, else the take-off/land button's arrow (once flyfly has seen it both ways)."""
        sticks = self._sticks_seen()
        if sticks is not None:
            return "air" if sticks else "ground"
        h = self.hud_filter.value("height", self.now())
        if h is not None and (h > 0.3 or h < 0.15):                  # in between: hovering very low, or landing
            return "air" if h > 0.3 else "ground"
        icon = self._button_icon(self._last_screen()) if self.icons else None
        if icon is not None and icon.sum() > 3:
            sim = {k: float(icon @ v / (np.linalg.norm(icon) * np.linalg.norm(v) + 1e-9)) for k, v in self.icons.items()}
            if len(sim) == 2:
                return "air" if sim["air"] > sim["ground"] else "ground"
            k, v = next(iter(sim.items()))
            if v > 0.93:
                return k
            if v < 0.88:
                return "ground" if k == "air" else "air"
        return None

    def looks_in_air(self):
        """Is the Neo in the air? What DJI Fly shows (screen_state), else what flyfly remembers (after ESC it hovers)."""
        st = self.screen_state()
        return self.in_air if st is None else st == "air"

    def _watch_screen(self, now):
        """Keep flyfly's idea of ground / air in line with DJI Fly's screen."""
        st = self.screen_state()
        if st is not None and st != self._said_state and self._sticks_seen() is not None:
            print("DJI Fly's screen: the Neo is " + ("in the air" if st == "air" else "on the ground") + ".", flush=True)
            self._said_state = st
        if st is None or self.seq or self.seq_end is not None:
            return
        if self._sticks_seen() is not None and st not in self.icons and self.layout.get("takeoff"):
            self._remember_icon(st)                  # the button's look, now that the joysticks tell which it is
        if not self.flying:
            if self.land_until is None:
                self.in_air = st == "air"            # e.g. after ESC you landed it with the phone
            return
        if self.land_until is not None or st == "air":
            self._ground_since = None
            return
        self._ground_since = self._ground_since if self._ground_since is not None else now
        if now - self._ground_since >= LANDED_AFTER_S:        # DJI Fly landed it (stuck, battery) or you did
            self.release()
            self.flying = self.in_air = False
            self.height, self._ground_since, self.landed_itself = 0.0, None, True
            print("DJI Fly shows the Neo on the ground: it has landed (by itself, or you landed it). flyfly let go "
                  "of the sticks. T takes off again.", flush=True)

    def _take_over(self, height):
        self.flying = self.in_air = True
        self._ground_since = None
        self.height = height
        self._fingers(0, 0, 0, 0)

    def _release_sticks(self):
        if self.down:
            L, R = self.layout["left"], self.layout["right"]
            self.phone.touch(ACTION_UP, LEFT_FINGER, L["cx"], L["cy"])
            self.phone.touch(ACTION_UP, RIGHT_FINGER, R["cx"], R["cy"])
            self.down = False
        self._finger_xy = []

    def release(self):
        """Let go of everything: the sticks spring back to the middle and the Neo hovers."""
        if self.button_at is not None:
            self._press(ACTION_UP, *self.button_at)
        self.seq, self.seq_end, self._window_wait = [], None, None
        self._release_sticks()

    def _you_have_the_sticks(self):
        """Your finger on the phone: flyfly lets go, and takes the sticks back resume_after_s after you let go."""
        ph = self.phone
        if getattr(ph, "user_touching", False) or time.time() - getattr(ph, "user_touch_last", 0.0) < self.nc["resume_after_s"]:
            if not self.user_has_sticks:
                self.user_has_sticks = True
                self._release_sticks()
                print("You have the sticks. flyfly takes them back "
                      f"{self.nc['resume_after_s']:.0f} s after you let go (ESC: keep them).", flush=True)
            return True
        if self.user_has_sticks:
            self.user_has_sticks = False
            print("flyfly has the sticks again.", flush=True)
        return False

    @property
    def status(self):
        if self.seq_end is not None:
            return "TAKING OFF (DJI Fly button)" if self.seq_what == "takeoff" else "LANDING (DJI Fly button)"
        return "YOU HAVE THE STICKS" if self.user_has_sticks else ""

    # -------------------------------------------------------------- interface used by the app
    def sense(self):
        now = self.now()
        if self.seq or self.seq_end is not None:
            self._run_buttons(now)
        if self.land_until is not None and now >= self.land_until:      # landed (throttle held down long enough)
            self.release()
            self.land_until, self.flying, self.in_air = None, False, False
            self.height = 0.0
        screen, t = self.phone.latest()
        self._screen = screen
        new_frame = screen is not None and t != getattr(self, "_frame_t", None)
        self._frame_t = t
        frame = None
        if screen is not None:
            x0, y0, x1, y1 = self.crop
            frame = screen[y0:y1, x0:x1]
            if new_frame:
                self._watch_picture(frame, now)
            if t != self._hud_frame and now - self._hud_last >= 0.2:       # DJI Fly's numbers, 5 times a second
                self._hud_frame, self._hud_last = t, now
                self.hud_filter.update(self._read_hud(screen), now)
                self._stick_votes = (self._stick_votes + [sticks_shown(screen, self.layout, self._finger_xy)])[-3:]
        self._watch_screen(now)
        h_read = self.hud_filter.value("height", now)
        if h_read is not None:
            self.height = max(0.0, h_read)                                # the real height: no more guessing
        return dict(t=now - self.t0, frame=frame, frame_age=(now - t) if screen is not None else 99.0,
                    frame_time=t if screen is not None else None,
                    height=self.height if self.flying else 0.0, yaw=self.yaw, yaw_rate=None,
                    vel_world=None, battery=None, flying=self.flying,
                    home_dist=self.hud_filter.value("distance", now) if self.flying else None,
                    height_read=h_read is not None, user_has_sticks=self.user_has_sticks,
                    takeoff_failed=self._once("takeoff_failed"), landed_itself=self._once("landed_itself"),
                    video_frozen=self.video_frozen)

    def _once(self, name):
        """A flag the nerve cord hears once."""
        v = getattr(self, name)
        setattr(self, name, False)
        return v

    def _read_hud(self, screen):
        """DJI Fly's read-out: dict(height, climb, distance, speed) or None (digits not learned yet / unreadable)."""
        if self.hud is None:
            return None
        r = self.hud.read(screen, self.now())
        if self.hud.just_forgot:
            self.hud.just_forgot = False
            print("DJI Fly's flight timer did not match the clock when read with the learned digits: flyfly "
                  "forgot them and learns them again (until then it does not read the screen).", flush=True)
        if self.hud.just_learned:
            self.hud.just_learned = False
            print("flyfly learned DJI Fly's digits from the flight timer: it now reads the height and distance "
                  "from the screen (saved for next time).", flush=True)
        return r

    def turned(self, yaw_rate, dt):
        """The eyes measured this turn (rad/s, + = right) over dt seconds: the heading follows the picture,
        also while you fly it yourself. (Adding up turn commands was off by 100-300 degrees after 5 minutes.)"""
        self.visual_heading = True
        self.yaw -= yaw_rate * dt

    def act(self, cmd):
        now = self.now()
        dt = min(0.2, now - getattr(self, "_last_act", now))
        self._last_act = now
        if not self.phone.running:
            self.flying = False
            return
        if cmd.action == "stop":                      # ESC: hands off, the Neo hovers, the phone flies it again
            self.release()
            self.flying, self.land_until, self.user_has_sticks = False, None, False
            return
        if cmd.action == "land" and not self.flying and self.seq_end is not None and self.seq_what == "takeoff":
            if self.seq or self._window_wait is not None:   # still at DJI Fly's take-off buttons: let go, no take-off
                self.release()
                print("Take-off cancelled.", flush=True)
                return
            self.seq_end = None                       # the Neo is already climbing: take the sticks, then land it
            self._take_over(self.nc["takeoff_height"])
        if cmd.action == "takeoff" and not self.flying and self.layout.get("takeoff"):
            if self.seq_end is None:
                if self.looks_in_air():               # already flying (e.g. after ESC): the button would LAND it
                    print("The Neo is in the air: flyfly takes the sticks instead of pressing DJI Fly's button "
                          "(in the air that button lands it).", flush=True)
                    self._take_over(self.height if self.in_air else self.nc["start_height"])
                    return
                self._takeoff_tries = 0
                self._start_buttons("takeoff")        # T: take off with DJI Fly's buttons
            return
        if cmd.action in ("takeoff", "takeover"):     # G (or no take-off button in the setup): you launched it
            if self.screen_state() == "ground":
                self.takeoff_failed = True
                print("DJI Fly shows the Neo on the ground: " + ("press T to take off (G is for a Neo that already "
                      "flies)." if self.layout.get("takeoff") else "take off with the phone, then press G (no take-off "
                      "button in the setup: run the setup again to mark it)."), flush=True)
                return
            self._take_over(self.nc["start_height"])
            return
        if cmd.action == "land" and self.flying and self.land_until is None and self.seq_end is None:
            st = self.screen_state()
            if st == "ground":
                print("DJI Fly shows the Neo on the ground: no need to land (its button would take off).", flush=True)
                self._release_sticks()
                self.flying = self.in_air = False
                return
            if self.layout.get("takeoff") and st == "air":   # same as take-off: DJI Fly's button, then hold the big one
                self._release_sticks()
                self._start_buttons("land")
            else:                                     # no button, or the screen does not show it flies: throttle down
                if self.layout.get("takeoff"):        # (lands it in the air, does nothing on the ground)
                    print("Landing with the throttle stick held down (DJI Fly's screen does not show for sure that "
                          "the Neo flies, and on the ground its button would take off).", flush=True)
                self.land_until = now + self.nc["land_hold_s"]
        if not self.flying or self.seq_end is not None:
            return
        if self.land_until is not None:              # landing: throttle fully down until it has landed
            self._fingers(0, -1.0, 0, 0)
            self.height = max(0.0, self.height - self.nc["full_stick_up_mps"] * dt)
            return
        if self._you_have_the_sticks():
            return
        yaw, thr, roll, pitch = sticks_for(cmd, self.nc)
        self._fingers(yaw, thr, roll, pitch)
        # what we told it to do: the estimate of heading and height when the picture / DJI Fly's numbers cannot tell
        if not self.visual_heading:
            self.yaw -= math.radians(cmd.yaw_rate) * dt
        if self.hud_filter.value("height", now) is None:
            self.height = float(np.clip(self.height + cmd.up * dt, 0.3, 30.0))

    def close(self):
        buttons_done = self.seq_end is not None and not self.seq and self._window_wait is None   # big button held
        landing = buttons_done and self.seq_what == "land"                 # DJI Fly is landing it
        in_air = self.in_air or (buttons_done and self.seq_what == "takeoff")   # DJI Fly took off: it hovers
        try:
            self.release()
        finally:
            self.phone.close()
        if landing:
            print("flyfly stopped. DJI Fly is landing the Neo (its land button was held).")
        elif in_air:
            print("flyfly let go of the sticks: the Neo hovers. Land it with the DJI Fly app.")
        else:
            print("flyfly stopped.")


def scale_layout(layout, sx, sy):
    out = dict(layout)
    for k in ("left", "right"):
        out[k] = dict(cx=layout[k]["cx"] * sx, cy=layout[k]["cy"] * sy, r=layout[k]["r"] * (sx + sy) / 2)
    x0, y0, x1, y1 = layout["picture"]
    out["picture"] = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
    if layout.get("takeoff"):
        to = layout["takeoff"]
        out["takeoff"] = dict(button=[to["button"][0] * sx, to["button"][1] * sy], hold=[to["hold"][0] * sx, to["hold"][1] * sy])
    out["ignore"] = [dict(cx=b["cx"] * sx, cy=b["cy"] * sy, r=b["r"] * (sx + sy) / 2) for b in layout.get("ignore", [])]
    out["screen"] = [round(layout["screen"][0] * sx), round(layout["screen"][1] * sy)]
    return out


def vision_crop(layout):
    """Part of the camera picture the fly looks at: everything below DJI Fly's top bar."""
    x0, y0, x1, y1 = layout["picture"]
    return int(x0), int(y0 + 0.12 * (y1 - y0)), int(x1), int(y1)


def vision_mask(layout):
    """True/False image for the crop: False where DJI Fly draws the joysticks (their moving knobs would
    look like motion to the fly) and its buttons marked in setup (the red record button looks like a fruit),
    True everywhere else."""
    x0, y0, x1, y1 = vision_crop(layout)
    m = np.ones((y1 - y0, x1 - x0), np.uint8)
    for k in ("left", "right"):
        L = layout[k]
        cv2.circle(m, (int(L["cx"] - x0), int(L["cy"] - y0)), int(1.35 * L["r"] + 10), 0, -1)
    for b in layout.get("ignore", []):
        cv2.circle(m, (int(b["cx"] - x0), int(b["cy"] - y0)), int(b["r"]), 0, -1)
    return m > 0
