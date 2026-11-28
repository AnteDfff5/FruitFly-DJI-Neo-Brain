"""Read the numbers DJI Fly shows over the camera picture: height, climb speed, distance from home, speed.

DJI Fly gives flyfly no telemetry, but it prints it on the screen (bottom left of the camera view):

    [icon] 0.6m  0.0m/s        height, climb speed
    [icon] - - m 0.0m/s        distance from the take-off point ("- -" without GPS, e.g. indoors), speed

and the flight time at the top right: 00'00".

The digits are DJI's own font, so flyfly learns them by itself in flight from the timer: its last digit
counts 0, 1, ... 9 once a second, and when the tens of seconds change the last digit has just become 0.
After 10 to 20 s in the air all ten shapes are known; they are saved (dji_digits.npz next to settings.toml)
and used from the start of the next flight. Until then nothing is read and flyfly works as before.

Everything here is in pixels of the mirrored phone screen. Where the text is (as fractions of the camera
picture marked in the setup) was measured on screenshots of DJI Fly 1.x on a 2000 x 900 phone.
"""
import math
import os

import cv2
import numpy as np

DIGITS_FILE = os.path.join(os.path.dirname(__file__), "..", "dji_digits.npz")

# where the text is, as fractions of the camera picture (x0, y0, x1, y1)
BOXES = {
    "row1": (0.019, 0.852, 0.30, 0.916),     # height, climb speed
    "row2": (0.019, 0.917, 0.30, 0.984),     # distance from home, speed
    "timer": (0.874, 0.025, 0.962, 0.095),   # flight time 00'00"
}
GW, GH = 10, 14                              # every glyph is compared at this size
# Measured on screenshots of DJI Fly (mirror size): copies of one digit differ by 0.07-0.19 (different sizes and
# places on the screen), different digits by at least 0.18, letters and icons are 0.24 or more from any digit.
# The timer's digits are always the same size and place, so there 0.12 separates "same" from "changed".
SAME = 0.12                                  # timer: mean pixel difference below which the digit did not change
KNOWN = 0.22                                 # a glyph closer than this to a digit's shape (and clearly closest) is it


def picture_box(layout, name):
    """Screen pixel box (x0, y0, x1, y1) of one text area, from the camera picture marked in the setup."""
    px0, py0, px1, py1 = layout["picture"]
    fx0, fy0, fx1, fy1 = BOXES[name]
    w, h = px1 - px0, py1 - py0
    return int(px0 + fx0 * w), int(py0 + fy0 * h), int(round(px0 + fx1 * w)), int(round(py0 + fy1 * h))


def text_mask(img):
    """White, colourless and brighter than what is right around it: DJI Fly's text."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    g = hsv[..., 2]
    k = max(5, int(round(img.shape[0] * 0.35)) | 1)              # wider than a stroke, narrower than a glyph
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    return (g > 200) & (hsv[..., 1] < 70) & (tophat > 25)


def glyphs(mask):
    """Connected shapes, left to right: list of dict(x, y, w, h, img) (img = the shape's own pixels)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 3:
            continue
        out.append(dict(x=int(x), y=int(y), w=int(w), h=int(h), img=(lab[y:y + h, x:x + w] == i)))
    return sorted(out, key=lambda b: b["x"])


def shape(g):
    """A glyph at the standard size (float 0..1), for comparing."""
    return cv2.resize(g["img"].astype(np.float32), (GW, GH), interpolation=cv2.INTER_AREA)


def diff(a, b):
    return float(np.abs(a - b).mean())


class Digits:
    """The ten digit shapes (learned from the timer, or loaded)."""

    def __init__(self, shapes=None):
        self.shapes = shapes                     # (10, GH, GW) or None

    @classmethod
    def load(cls, path=DIGITS_FILE):
        try:
            d = np.load(path)
            s = d["shapes"].astype(np.float32)
            return cls(s if s.shape == (10, GH, GW) else None)
        except (OSError, KeyError, ValueError):
            return cls(None)

    def save(self, path=DIGITS_FILE):
        try:
            np.savez(path, shapes=self.shapes)
        except OSError:
            pass

    @property
    def ready(self):
        return self.shapes is not None

    def read(self, g):
        """The digit this glyph is, or None if it is not one of them (a letter, an icon, noise)."""
        if not self.ready or not (0.15 < g["w"] / g["h"] < 0.95):
            return None
        d = np.abs(self.shapes - shape(g)[None]).mean(axis=(1, 2))
        best = int(np.argmin(d))
        second = float(np.partition(d, 1)[1])
        if d[best] > KNOWN or second - d[best] < 0.03:            # not clearly one digit
            return None
        return best


class TimerLearner:
    """Learns the ten digits by watching the flight timer count: each time its last digit changes it went
    up by one; when the tens of seconds change at the same moment, the last digit has just become 0."""

    def __init__(self):
        self.prev = None                         # (last digit shape, tens shape) of the previous picture
        self.pending = None                      # a change seen once: must hold for a second picture
        self.count = None                        # value of the last digit, once a 0 was seen
        self.votes = [[] for _ in range(10)]     # shapes seen for each value

    def feed(self, mask):
        """One picture of the timer area. Returns Digits once all ten are learned, else None."""
        g = [b for b in glyphs(mask) if b["h"] >= 0.3 * mask.shape[0]]
        if not g:
            return None
        hmax = max(b["h"] for b in g)
        d = [b for b in g if b["h"] >= 0.8 * hmax and b["w"] / b["h"] < 0.95]   # digits, not the ' and " marks
        if len(d) != 4:
            self.prev = self.pending = None
            return None
        last, tens = shape(d[3]), shape(d[2])
        if self.prev is None:
            self.prev = (last, tens)
            return None
        if diff(last, self.prev[0]) < SAME:                        # no change
            self.pending = None
            if self.count is not None:
                self.votes[self.count].append(last)
            return None
        if self.pending is None or diff(last, self.pending[0]) >= SAME:   # a new shape: wait for one more picture
            self.pending = (last, tens)
            return None
        tens_changed = diff(tens, self.prev[1]) >= SAME
        self.prev, self.pending = (last, tens), None
        if tens_changed:
            self.count = 0
        elif self.count is not None:
            self.count = (self.count + 1) % 10
        if self.count is not None:
            self.votes[self.count].append(last)
        return self._result()

    def _result(self):
        if any(len(v) < 2 for v in self.votes):
            return None
        for v in self.votes:                                       # every shape seen for one value must agree
            if max(diff(a, b) for a in v for b in v) >= SAME:      # (a count that slipped by one does not)
                self.__init__()
                return None
        shapes = np.stack([np.mean(v, axis=0) for v in self.votes]).astype(np.float32)
        for i in range(10):                                        # each must be its own shape...
            for j in range(i + 1, 10):
                if diff(shapes[i], shapes[j]) < SAME:
                    self.__init__()                                # ... or something went wrong: start again
                    return None
        return Digits(shapes)


def read_numbers(mask, digits, points=False):
    """The numbers in one row of text, left to right; None for a number shown as "- -" (no value), NaN for
    one that could not be read.
    "0.6m 0.0m/s" -> [0.6, 0.0];  "- - m 0.0m/s" -> [None, 0.0]. A small shape on the baseline between two
    digits is the decimal point; any other shape (a letter, an icon) ends a number."""
    gs = [b for b in glyphs(mask) if b["x"] > 0]                   # a shape cut by the box edge is the icon
    tall = max([b["h"] for b in gs if 0.15 < b["w"] / b["h"] < 0.95] or [0])
    if tall == 0:
        return []
    kinds = []
    for b in gs:
        v = digits.read(b) if b["h"] >= 0.6 * tall * 0.75 else None
        if v is not None:
            kinds.append(("digit", v, b))
        elif b["h"] <= 0.3 * tall and b["w"] <= 0.4 * tall and b["w"] <= 2.5 * b["h"]:
            kinds.append(("dot", None, b))
        elif b["w"] >= 1.5 * b["h"] and b["h"] <= 0.25 * tall:
            kinds.append(("dash", None, b))
        else:
            kinds.append(("other", None, b))
    out, cur, dashes, had = [], "", 0, []

    def number(text):                    # a digit missing after the point ("1.") = misread, not 1.0
        had.append("." in text)
        return float(text) if not text.endswith(".") else math.nan

    for i, (k, v, b) in enumerate(kinds):
        if k == "digit":
            cur += str(v)
            continue
        if k == "dot" and cur and "." not in cur and i + 1 < len(kinds) and kinds[i + 1][0] == "digit":
            prev = kinds[i - 1][2]
            if abs((prev["y"] + prev["h"]) - (b["y"] + b["h"])) <= 2:   # on the baseline of the digits
                cur += "."
                continue
        if k == "dash" and not cur:
            dashes += 1
            continue
        if cur:
            out.append(number(cur))
        elif dashes >= 2:                                           # "- -": shown, but no value
            out.append(None)
        cur, dashes = "", 0
    if cur:
        out.append(number(cur))
    elif dashes >= 2:
        out.append(None)
    return (out, had) if points else out


def timer_seconds(mask, digits):
    """The flight timer (mm'ss") in seconds, read with the known digits, or None."""
    g = [b for b in glyphs(mask) if b["h"] >= 0.3 * mask.shape[0]]
    if not g:
        return None
    hmax = max(b["h"] for b in g)
    d = [digits.read(b) for b in g if b["h"] >= 0.8 * hmax and b["w"] / b["h"] < 0.95]
    if len(d) != 4 or any(v is None for v in d) or d[2] > 5:
        return None
    return 600 * d[0] + 60 * d[1] + 10 * d[2] + d[3]


class HudReader:
    """Reads DJI Fly's flight read-out from the mirrored screen. read(screen, now) -> dict or None.

    It keeps checking itself: the flight timer, read with the learned digits, must step up one second at a time.
    If it does not (twice among its last 30 steps), the digits are thrown away and learned again."""

    def __init__(self, layout, digits=None, learn=True, path=DIGITS_FILE):
        self.layout, self.path, self.learn = layout, path, learn
        self.digits = digits if digits is not None else Digits.load(path)
        self.learner = TimerLearner() if (learn and not self.digits.ready) else None
        self.just_learned = self.just_forgot = False
        self._timer = None                       # (timer seconds, clock) when it last changed
        self._steps = []                         # the timer's last steps: True = one second up, as it should

    def crop(self, screen, name):
        x0, y0, x1, y1 = picture_box(self.layout, name)
        h, w = screen.shape[:2]
        return screen[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]

    def _check(self, timer_mask, now):
        """The timer, read with the learned digits, must step up one second at a time (it stands still on the
        ground; a new flight starts again from 0). Two steps backwards or ahead of the clock among the last 30 mean
        the digits are wrong (digits off by one go wrong every ten seconds): forget them and learn them again."""
        sec = timer_seconds(timer_mask, self.digits)
        if sec is None or now is None:
            return True
        if self._timer is None:
            self._timer = (sec, now)
            return True
        last, last_now = self._timer
        if sec == last:                                            # not counting, or the same second
            return True
        self._timer = (sec, now)
        step = sec - last
        if step < 0 and sec <= 2:                                  # a new flight: the timer started again
            self._steps = []
            return True
        self._steps = (self._steps + [0 < step <= (now - last_now) + 1.5])[-30:]
        if self._steps.count(False) >= 2:                          # wrong digits go wrong at every ten seconds
            self.digits, self._timer, self._steps = Digits(None), None, []
            self.learner = TimerLearner() if self.learn else None
            self.just_forgot = True
            try:
                os.remove(self.path)
            except OSError:
                pass
            return False
        return True

    def read(self, screen, now=None):
        """dict(height, climb, distance, speed) in m and m/s (None where nothing readable), or None if the
        digits are not known yet. now: the clock (s), for the self-check against the flight timer."""
        timer = text_mask(self.crop(screen, "timer"))
        if self.learner is not None:
            d = self.learner.feed(timer)
            if d is not None:
                self.digits, self.learner, self.just_learned = d, None, True
                d.save(self.path)
        if not self.digits.ready or not self._check(timer, now):
            return None
        r1, p1 = read_numbers(text_mask(self.crop(screen, "row1")), self.digits, points=True)
        r2 = read_numbers(text_mask(self.crop(screen, "row2")), self.digits)
        self._had_point = {"row1": bool(p1 and p1[0])}
        if not r1 or not r2:
            return None
        out = {}
        for key, row, i in (("height", r1, 0), ("climb", r1, 1), ("distance", r2, 0), ("speed", r2, 1)):
            v = row[i] if len(row) > i else math.nan
            if v is not None and (math.isnan(v) or v < 0 or v > 2000):
                continue                                            # not readable this time: leave it out
            out[key] = v
        if "height" in out and len(r1) and isinstance(r1[0], float) and not self._had_point.get("row1", True):
            del out["height"]                                       # DJI always shows the height with a point:
        return out or None                                          # without one, the point was missed


class HudFilter:
    """Keeps only believable readings: the median of the last three, and nothing that jumped faster than a
    Neo can fly. value(name) is None when there was no good reading for `stale_s` seconds."""

    MAX_RATE = {"height": 3.0, "distance": 10.0}       # m/s: faster than this = misread

    def __init__(self, stale_s=2.0):
        self.stale_s = stale_s
        self.hist = {k: [] for k in ("height", "distance", "climb", "speed")}
        self.good = {}                                  # name -> (value, time)

    def update(self, reading, now):
        if reading is None:
            return
        for k, v in reading.items():
            if v is None:
                if k == "distance":                    # "- - m": no GPS, no distance
                    self.good.pop(k, None)
                continue
            h = self.hist[k] = (self.hist[k] + [(v, now)])[-3:]
            if len(h) < 3:
                continue
            med = float(np.median([x for x, _ in h]))
            last = self.good.get(k)
            rate = self.MAX_RATE.get(k)
            if last is not None and rate is not None and abs(med - last[0]) > rate * (now - last[1]) + 0.3:
                continue
            self.good[k] = (med, now)

    def value(self, k, now):
        v = self.good.get(k)
        return v[0] if v is not None and now - v[1] <= self.stale_s else None
