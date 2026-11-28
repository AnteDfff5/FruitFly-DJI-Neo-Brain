"""Reading DJI Fly's flight numbers from the screen (flyfly/hud.py) and using them (neo.py, cord.py).

tests/dji_text.npz holds only text: the white-text masks of the read-out rows and the timer, cut from
four screenshots of DJI Fly on a real phone at the size flyfly mirrors it (1280 px wide), and the shapes
of the digits seen there (0 1 2 3 5 6 7)."""
import math
import os
import time

import cv2
import numpy as np

from flyfly import hud
from flyfly.config import load
from flyfly.cord import Command, Cord, HomeByDistance

DATA = np.load(os.path.join(os.path.dirname(__file__), "dji_text.npz"))


def real_digits():
    """The real DJI digit shapes from the screenshots; the three not seen there (4 8 9) never match."""
    shapes = np.full((10, hud.GH, hud.GW), 0.5, np.float32)
    for d, s in zip(DATA["digits"], DATA["shapes"]):
        shapes[int(d)] = s
    return hud.Digits(shapes)


def test_reads_the_real_dji_fly_read_out():
    dg = real_digits()
    assert hud.read_numbers(DATA["shot0_row1"], dg) == [0.0, 0.0]          # on the ground: 0.0m 0.0m/s
    assert hud.read_numbers(DATA["shot3_row1"], dg) == [0.6, 0.0]          # in the air: 0.6m 0.0m/s
    assert hud.read_numbers(DATA["shot3_row2"], dg)[:2] == [None, 0.0]     # indoors: - - m 0.0m/s


def test_letters_and_icons_are_not_digits():
    dg = real_digits()
    row = hud.glyphs(DATA["shot3_row1"].astype(bool))
    read = [dg.read(b) for b in row]
    assert read[:3] == [0, None, 6]                                       # 0 . 6
    assert sum(r is not None for r in read) == 4                          # 0 6 0 0: not m, /, s, the joystick arrow


# ------------------------------------------------------------------ learning the digits from the timer
FONT, W, H = cv2.FONT_HERSHEY_SIMPLEX, 1280, 576


def screen(t_s, height=None, climb=0.0, dist=None, speed=0.0, sky=False):
    """A pretend DJI Fly screen: timer at the top right, read-out at the bottom left (a different font from
    DJI's, which is fine: flyfly learns whatever font the timer uses)."""
    img = np.full((H, W, 3), (200, 205, 210) if sky else (40, 60, 80), np.uint8)
    img[:, :102] = img[:, 1126:] = 30
    rng = np.random.default_rng(int(t_s * 100))
    img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)

    def put(text, x, y, size):
        cv2.putText(img, text, (x, y), FONT, size, (255, 255, 255), 2, cv2.LINE_AA)
    m, s = divmod(int(t_s), 60)
    put(f"{m:02d}'{s:02d}\"", 1003, 46, 0.62)
    if height is not None:
        put(f"{height:.1f}m", 125, 522, 0.62)
        put(f"{climb:.1f}m/s", 200, 522, 0.45)
    put("- - m" if dist is None else f"{dist:.1f}m", 125, 560, 0.62)
    put(f"{speed:.1f}m/s", 220, 560, 0.45)
    return img


LAYOUT = dict(picture=[102.4, 0.0, 1126.4, 576.0])


def test_learns_the_digits_from_the_flight_timer_then_reads(tmp_path):
    path = str(tmp_path / "digits.npz")
    r = hud.HudReader(LAYOUT, digits=hud.Digits(None), path=path)
    assert r.read(screen(0.0, 1.2)) is None                               # nothing known yet
    t, got = 6.0, None
    while t < 40 and got is None:                                         # 20 pictures a second
        r.read(screen(t, 1.2))
        got = r.digits if r.digits.ready else None
        t += 0.05
    assert got is not None and 15 < t < 30                                # learned during the first ~20 s
    assert hud.Digits.load(path).ready                                    # saved for the next flight
    for h, d in ((1.2, None), (12.7, 48.9), (0.4, 3.5), (9.8, 26.0), (4.5, 103.1)):
        res = r.read(screen(t, h, 0.3, d, 2.0))
        assert res["height"] == h and res["distance"] == d                  # the two that are used


def test_a_flicker_does_not_teach_a_wrong_digit():
    r = hud.HudReader(LAYOUT, digits=hud.Digits(None), path="/nonexistent/x.npz")
    t = 6.0
    while t < 40 and not r.digits.ready:
        img = screen(t, 1.0)
        if int(t * 20) % 37 == 0:                                          # now and then a garbled picture
            img[20:60, 1000:1100] = 255
        r.read(img)
        t += 0.05
    for s in range(10, 20):                                                # it reads the timer's own digits back
        assert hud.read_numbers(hud.text_mask(r.crop(screen(s, 1.0), "row1")), r.digits)[:1] == [1.0]


def test_filter_keeps_believable_readings():
    f = hud.HudFilter()
    for k, h in enumerate((1.0, 1.1, 1.0, 9.0, 1.1, 1.2)):                 # one misread "9.0"
        f.update(dict(height=h, distance=None), k * 0.2)
    assert abs(f.value("height", 1.0) - 1.1) < 0.11 and f.value("distance", 1.0) is None
    for k, h in enumerate((7.0, 7.1, 7.0, 7.2)):                           # a real jump of 6 m in 0.2 s: impossible
        f.update(dict(height=h), 1.2 + k * 0.2)
    assert f.value("height", 1.8) < 2.0
    assert f.value("height", 5.0) is None                                  # too old: no value


# ------------------------------------------------------------------ way home from the distance
def _fly_home_with_distance(seed):
    """Wander for 2 minutes (commands 20 % slower than the real flight, turn rate 5 % off), then steer to where
    HomeByDistance says home is. Returns (true distance at the end, how far it got from home)."""
    rng = np.random.default_rng(seed)
    hb = HomeByDistance()
    x = y = psi = 0.0
    dt, far = 0.05, 0.0
    for k in range(int(300 / dt)):
        going_home = k * dt > 120
        if going_home:
            err = math.atan2(hb.p[1], hb.p[0])                                  # + = home to the left
            w, fwd, right = float(np.clip(1.5 * err, -1.0, 1.0)), 0.8 * max(0.2, math.cos(err)), 0.0
            if math.hypot(*hb.p) < 0.8:
                break
        else:
            w = math.radians(40) * math.sin(k * dt / 7.0) + math.radians(rng.normal(0, 5))
            if math.hypot(x, y) > 15:                                           # a leash, like the real one
                w = math.radians(60)
            fwd, right = 0.8, 0.1 * math.sin(k * dt / 3.0)
        psi += w * dt
        x += 1.2 * (fwd * math.cos(psi) + right * math.sin(psi)) * dt
        y += 1.2 * (fwd * math.sin(psi) - right * math.cos(psi)) * dt
        far = max(far, math.hypot(x, y))
        hb.step(dt, w * 1.05, fwd, right)
        if k % 4 == 0:
            hb.distance(round(math.hypot(x, y), 1))
    return math.hypot(x, y), far


def test_home_by_distance_finds_home_without_a_heading():
    for seed in range(3):
        end, far = _fly_home_with_distance(seed)
        assert far > 12 and end < 2.5


def test_cord_uses_the_distance_read_out_for_the_way_home():
    cfg = load()
    cord = Cord(cfg, None, mode="reflex")
    cord.state, cord.flight_start = "FLY", 0.0
    eyes = dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False, yaw_rate=0.0)
    # flying straight ahead (heading 0) away from home at 1 m/s, but the commands say 0.5 m/s
    cmd = None
    for k in range(200):
        s = dict(flying=True, yaw=0.0, height=1.2, home_dist=round(1.0 * k * 0.05, 1))
        cord.last_cmd = Command(fwd=0.5)
        cmd, info = cord.tick(s, eyes, 0.05)
    assert abs(info["home"][2] - 9.9) < 0.6 and abs(cord.x - 9.9) < 0.6     # where the read-out says, not 5 m
    assert cord.hbd is not None


def test_no_counting_while_you_have_the_sticks():
    cord = Cord(load(), None, mode="reflex")
    cord.state, cord.flight_start = "FLY", 0.0
    eyes = dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False)
    for _ in range(40):
        cord.last_cmd = Command(fwd=1.0)
        cord.tick(dict(flying=True, yaw=0.0, height=1.2, user_has_sticks=True), eyes, 0.05)
    assert cord.x == 0.0 and cord.y == 0.0


# ------------------------------------------------------------------ the Neo body
class FakePhone:
    def __init__(self, img):
        self.img, self.size, self.events, self.running = img, (img.shape[1], img.shape[0]), [], True

    def latest(self):
        return self.img, time.time()

    def touch(self, action, pid, x, y):
        self.events.append((action, pid, round(x), round(y)))

    def close(self):
        pass


NEO_LAYOUT = dict(screen=[W, H], left=dict(cx=280, cy=420, r=110), right=dict(cx=950, cy=420, r=110),
                  picture=[102.4, 0.0, 1126.4, 576.0], takeoff=dict(button=[183, 124], hold=[614, 230]))


def _neo(img, digits):
    from flyfly.neo import NeoBody
    cfg = load()
    b = NeoBody(cfg, phone=FakePhone(img), layout=dict(NEO_LAYOUT))
    b.hud = hud.HudReader(b.layout, digits=digits, learn=False)
    return b


def _learned():
    r = hud.HudReader(LAYOUT, digits=hud.Digits(None), path="/nonexistent/x.npz")
    t = 6.0
    while not r.digits.ready:
        r.read(screen(t, 1.0))
        t += 0.05
    return r.digits


def _flying(img):
    """DJI Fly in flight: its joysticks are on the screen too."""
    from flyfly.neo import draw_dji_sticks
    return draw_dji_sticks(img, NEO_LAYOUT)


def test_neo_reads_its_height_from_the_screen():
    dg = _learned()
    b = _neo(_flying(screen(50.0, 2.4, dist=7.5)), dg)
    b.act(Command(action="takeover"))
    for _ in range(4):
        b._hud_last = -1.0
        s = b.sense()
    assert s["height"] == 2.4 and s["height_read"] and s["home_dist"] == 7.5
    b.act(Command(up=1.0))                                                 # no more adding up commands
    assert b.height == 2.4


def test_t_while_the_neo_hovers_takes_the_sticks_instead_of_landing_it():
    dg = _learned()
    b = _neo(_flying(screen(50.0, 1.6)), dg)
    for _ in range(4):
        b._hud_last = -1.0
        b.sense()
    b.act(Command(action="takeoff"))                                       # T, but DJI Fly shows 1.6 m
    assert b.flying and b.seq_end is None
    assert not any(e[1] == 13 for e in b.phone.events)                      # DJI Fly's button was not touched


def test_no_joysticks_beats_the_height_read_out():
    """Landed on a shelf 1.6 m above the take-off point: DJI Fly says 1.6 m but hides its joysticks (on the
    ground). The joysticks win: T presses the take-off button."""
    dg = _learned()
    b = _neo(screen(50.0, 1.6), dg)
    for _ in range(4):
        b._hud_last = -1.0
        b.sense()
    assert b.screen_state() == "ground"
    b.act(Command(action="takeoff"))
    assert b.seq_end is not None


def test_reads_over_a_bright_sky_too():
    dg = _learned()
    r = hud.HudReader(LAYOUT, digits=dg, learn=False)
    res = r.read(screen(70.0, 3.7, dist=18.2, sky=True))
    assert res["height"] == 3.7 and res["distance"] == 18.2


def _button_screen(arrow_up):
    img = np.full((H, W, 3), (60, 70, 80), np.uint8)
    x, y = NEO_LAYOUT["takeoff"]["button"]
    cv2.circle(img, (x, y), 26, (40, 40, 40), -1)
    tip, tail = ((y - 14), (y + 8)) if arrow_up else ((y + 8), (y - 14))
    cv2.arrowedLine(img, (x, tail), (x, tip), (255, 255, 255), 4, tipLength=0.5)
    cv2.ellipse(img, (x, y + 12), (12, 4), 0, 0, 360, (255, 255, 255), 2)
    return img


def test_the_take_off_button_tells_ground_from_air_once_seen_both_ways():
    """DJI Fly's take-off button shows an arrow up on the ground and down in the air. flyfly keeps a picture of it
    after a take-off and after a landing, and then knows, without DJI Fly's numbers, whether T would land it."""
    b = _neo(_button_screen(True), hud.Digits(None))
    b._remember_icon("ground")
    b.phone.img = b._screen = _button_screen(False)                        # flyfly looks again
    b._remember_icon("air")
    assert b.looks_in_air() is True
    b.phone.img = b._screen = _button_screen(True)
    assert b.looks_in_air() is False


def test_wrong_digits_are_noticed_and_thrown_away(tmp_path):
    """If the learned digits were off by one (say the mirror froze for a second while learning), every number
    would be read wrong. The timer, read with them, then does not go up one second per second: flyfly notices,
    forgets the digits and learns them again."""
    good = _learned()
    shifted = hud.Digits(np.roll(good.shapes, 1, axis=0))                # every digit read as the next one
    path = str(tmp_path / "digits.npz")
    shifted.save(path)
    r = hud.HudReader(LAYOUT, path=path)
    assert r.digits.ready
    forgot, t = False, 30.0
    while t < 45 and not forgot:
        r.read(screen(t, 1.0), now=t)
        forgot = r.just_forgot
        t += 0.2
    assert forgot and not r.digits.ready and r.learner is not None
    while t < 90 and not r.digits.ready:                                  # ... and learns them again
        r.read(screen(t, 1.0), now=t)
        t += 0.05
    assert r.read(screen(t, 2.3, dist=4.1), now=t)["height"] == 2.3


def test_right_digits_pass_the_timer_check():
    r = hud.HudReader(LAYOUT, digits=_learned(), learn=False)
    for k in range(200):
        t = 50.0 + k * 0.2
        assert r.read(screen(t, 1.4), now=t)["height"] == 1.4
    assert r.digits.ready


def test_a_timer_standing_still_on_the_ground_is_not_a_mistake():
    r = hud.HudReader(LAYOUT, digits=_learned(), learn=False)
    for k in range(100):                                                  # 20 s on the ground: 00'00"
        r.read(screen(0.0, 0.0), now=k * 0.2)
    for k in range(100):                                                  # then it flies and the timer counts
        r.read(screen(k * 0.2, 1.0), now=20.0 + k * 0.2)
    assert r.digits.ready and not r.just_forgot
