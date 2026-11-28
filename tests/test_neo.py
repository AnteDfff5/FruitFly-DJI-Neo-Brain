"""DJI Neo path without a phone: a fake scrcpy server (real H.264 video + control socket) and a fake phone."""
import socket
import struct
import threading
import time

import av
import cv2
import numpy as np
import pytest

from flyfly import phone as phone_mod
from flyfly.config import load
from flyfly.cord import Command
from flyfly.neo import (NeoBody, stick_positions, sticks_for, vision_crop, draw_dji_sticks, sticks_shown,
                        LEFT_FINGER, RIGHT_FINGER, BUTTON_FINGER, FROZEN_AFTER_S)

W, H = 640, 288        # a landscape phone screen, scaled like scrcpy's max_size does


def parse_touch(b):
    """Read a control message the way the scrcpy server's ControlMessageReader does."""
    typ, action, pid, x, y, w, h, p, ab, bt = struct.unpack(">BBqiiHHHii", b)
    return dict(type=typ, action=action, pid=pid, x=x, y=y, w=w, h=h, pressure=p / 0xFFFF, ab=ab, bt=bt)


def test_touch_message_layout():
    m = phone_mod.touch_message(phone_mod.ACTION_MOVE, 12, 100, 50, W, H, 1.0)
    assert len(m) == 32
    d = parse_touch(m)
    assert (d["type"], d["action"], d["pid"], d["x"], d["y"], d["w"], d["h"]) == (2, 2, 12, 100, 50, W, H)
    assert d["pressure"] == 1.0 and d["ab"] == 0 and d["bt"] == 0


def h264_stream(n=15):
    out = []
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = W, H, "yuv420p"
    enc.options = {"tune": "zerolatency", "preset": "ultrafast"}
    for i in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        img[:, : (i * 40) % W] = (0, 0, 255)
        for p in enc.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            out.append(bytes(p))
    for p in enc.encode():
        out.append(bytes(p))
    return b"".join(out)


class FakeScrcpyServer:
    """Listens like `adb forward` + scrcpy server: 1st connection = video (dummy byte, then H.264), 2nd = control."""

    def __init__(self):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(2)
        self.port = self.srv.getsockname()[1]
        self.control_bytes = b""
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        v, _ = self.srv.accept()
        v.sendall(b"\x00")
        c, _ = self.srv.accept()
        v.sendall(h264_stream())
        c.settimeout(3)
        try:
            while True:
                d = c.recv(4096)
                if not d:
                    break
                self.control_bytes += d
        except OSError:
            pass


def test_phone_against_fake_scrcpy(monkeypatch):
    srv = FakeScrcpyServer()
    monkeypatch.setattr(phone_mod, "find_adb", lambda: "adb")
    monkeypatch.setattr(phone_mod.Phone, "_check_device", lambda self: None)
    monkeypatch.setattr(phone_mod.Phone, "_run", lambda self, args, quiet=False: "")
    monkeypatch.setattr(phone_mod.subprocess, "Popen", lambda *a, **k: type("P", (), {"terminate": lambda s: None})())
    p = phone_mod.Phone(port=srv.port)
    assert p.size == (W, H)                                   # decoded the real H.264 stream
    img, t = p.latest()
    assert img.shape == (H, W, 3) and time.time() - t < 5
    p.touch(phone_mod.ACTION_DOWN, 11, 10, 20)
    p.touch(phone_mod.ACTION_MOVE, 11, 9999, -5)              # clamped to the screen
    p.touch(phone_mod.ACTION_UP, 11, 10, 20)
    time.sleep(0.3)
    p.close()
    msgs = [parse_touch(srv.control_bytes[i:i + 32]) for i in range(0, len(srv.control_bytes), 32)]
    assert [m["action"] for m in msgs] == [0, 2, 1]
    assert all(m["w"] == W and m["h"] == H for m in msgs)     # must match the video size or the phone ignores it
    assert (msgs[1]["x"], msgs[1]["y"]) == (W - 1, 0)
    assert msgs[2]["pressure"] == 0.0


def test_phone_reports_refused_touches(monkeypatch):
    """The phone side's errors must reach the user (they used to be swallowed)."""
    import io
    srv = FakeScrcpyServer()
    log = (b"[server] ERROR: Controller error\n"
           b"java.lang.SecurityException: Injecting input events requires the caller (or the source of the "
           b"instrumentation, if any) to have the INJECT_EVENTS permission.\n")
    monkeypatch.setattr(phone_mod, "find_adb", lambda: "adb")
    monkeypatch.setattr(phone_mod.Phone, "_check_device", lambda self: None)
    monkeypatch.setattr(phone_mod.Phone, "_run", lambda self, args, quiet=False: "")
    monkeypatch.setattr(phone_mod.subprocess, "Popen",
                        lambda *a, **k: type("P", (), {"terminate": lambda s: None, "stdout": io.BytesIO(log)})())
    p = phone_mod.Phone(port=srv.port)
    time.sleep(0.2)
    p.close()
    assert p.touch_error == phone_mod.NO_TOUCH_HELP


LAYOUT = dict(screen=[W, H], left=dict(cx=100, cy=220, r=50), right=dict(cx=540, cy=220, r=50), picture=[0, 0, W, H])


class FakePhone:
    """A phone with DJI Fly on it, as far as flyfly can tell: the joysticks show only while the Neo is in the
    air. hold: where DJI Fly's big take-off/land button is; holding it long_s or longer takes off or lands."""

    def __init__(self, air=False, hold=None, long_s=0.05, takes_off=True, button=(60, 40), window_after=0.3):
        self.size, self.events, self.running = (W, H), [], True
        self.air, self.hold, self.long_s, self.takes_off = air, hold, long_s, takes_off
        self.button, self.window_after = button, window_after
        self.down_t, self.window_t = None, None            # window_t: when DJI Fly's window shows (after a tap)

    def window_open(self):
        return self.window_t is not None and time.time() >= self.window_t

    def latest(self):
        img = np.full((H, W, 3), (30, 90, 160), np.uint8)    # a coloured camera picture (wood floor)
        if self.air:
            draw_dji_sticks(img, LAYOUT)
        if self.hold and self.window_open():                # DJI Fly's take-off window: grey round button, white words
            cv2.circle(img, tuple(self.hold), 45, (95, 95, 95), -1)
            cv2.putText(img, "Take Off", (self.hold[0] - 30, self.hold[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return img, time.time()

    def touch(self, action, pid, x, y):
        self.events.append((action, pid, round(x), round(y)))
        if pid != BUTTON_FINGER or not self.hold:
            return
        if (round(x), round(y)) == tuple(self.button) and action == 1:      # tap: the window opens (or closes)
            self.window_t = None if self.window_t is not None else time.time() + self.window_after
        if (round(x), round(y)) == tuple(self.hold):
            if action == 0:
                self.down_t = time.time() if self.window_open() else None   # pressed before the window was there
            elif action == 1 and self.down_t is not None:
                if time.time() - self.down_t >= self.long_s and (self.air or self.takes_off):
                    self.air = not self.air                 # held long enough: it takes off / lands
                    self.window_t = None
                self.down_t = None

    def close(self):
        self.running = False


def look(b, seconds=0.6):
    """Let flyfly look at the screen for a while (it checks 5 times a second)."""
    t0 = time.time()
    while time.time() - t0 < seconds:
        b.sense()
        time.sleep(0.02)


def button_events(ph):
    return [e for e in ph.events if e[1] == BUTTON_FINGER]


TO = dict(button=[60, 40], hold=[320, 150])


def test_stick_mapping_mode2():
    (l, r) = stick_positions(LAYOUT, yaw=0.5, throttle=1.0, roll=-1.0, pitch=0.5, mode=2)
    assert l == (125, 170) and r == (490, 195)     # left: right 25 px (turn right), up 50 (climb); right: left 50, up 25


def test_neo_body_takeover_fly_land_release():
    cfg = load()
    ph = FakePhone()
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT))
    x0, y0 = b.crop[:2]
    assert not b.vision_mask[220 - y0, 100 - x0] and not b.vision_mask[220 - y0, 540 - x0]   # sticks ignored
    assert b.vision_mask[144 - y0, 320 - x0]                                               # picture centre used
    b2 = NeoBody(cfg, phone=FakePhone(), layout=dict(LAYOUT, ignore=[dict(cx=600, cy=144, r=25)]))
    assert not b2.vision_mask[144 - y0, 600 - x0] and b2.vision_mask[144 - y0, 320 - x0]   # marked button ignored
    b.act(Command(action="takeoff"))                          # T: you launched it, flyfly takes the sticks
    assert b.flying and (0, LEFT_FINGER, 100, 220) in ph.events and (0, RIGHT_FINGER, 540, 220) in ph.events
    ph.events.clear()
    b.act(Command(fwd=0.6, yaw_rate=-30))                     # forward + turn left
    (l_ev, r_ev) = ph.events[-2:]
    assert l_ev[2] < 100 and r_ev[3] < 220                    # left knob moved left (turn left), right knob up (forward)
    b.act(Command(action="land"))
    b.act(Command())
    assert ph.events[-2][3] == 220 + 50                       # landing: throttle stick held fully down
    b.land_until = time.time() - 1                            # pretend the landing time has passed
    s = b.sense()
    assert not s["flying"] and ph.events[-1][0] == 1          # fingers lifted (sticks back to the middle)
    b.act(Command(action="takeoff"))
    ph.events.clear()
    b.act(Command(action="stop"))                             # ESC: let go at once
    assert [e[0] for e in ph.events] == [1, 1] and not b.flying


def test_small_commands_pass_the_deadzone():
    nc = load()["neo"]
    yaw, thr, roll, pitch = sticks_for(Command(fwd=0.05), nc)
    assert pitch >= nc["deadzone"] and yaw == thr == roll == 0.0


def test_button_takeoff_then_sticks():
    """T with DJI Fly's take-off buttons in the setup: tap the button, hold the big one, then take the sticks."""
    cfg = load()
    cfg["neo"].update(takeoff_hold_s=0.1, takeoff_wait_s=0.8)
    ph = FakePhone(hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeoff"))
    t0 = time.time()
    while not b.flying and time.time() - t0 < 5:
        b.sense()
        time.sleep(0.02)
    assert b.flying and b.height == cfg["neo"]["takeoff_height"]
    taps = [e for e in ph.events if e[1] == BUTTON_FINGER]
    assert taps == [(0, BUTTON_FINGER, 60, 40), (1, BUTTON_FINGER, 60, 40), (0, BUTTON_FINGER, 320, 150), (1, BUTTON_FINGER, 320, 150)]
    assert (0, LEFT_FINGER, 100, 220) in ph.events                 # then it holds the sticks


def test_button_takeoff_cancelled_by_esc_and_g_takes_over():
    cfg = load()
    ph = FakePhone(hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=dict(button=[60, 40], hold=[320, 150])))
    b.act(Command(action="takeoff"))
    t0 = time.time()
    while time.time() - t0 < 1.7:                                  # until it is holding the big button
        b.sense()
        time.sleep(0.02)
    assert b.button_at == (320, 150)
    b.act(Command(action="stop"))                                  # ESC: let go at once, no take-off
    assert b.button_at is None and not b.flying and ph.events[-1][:2] == (1, BUTTON_FINGER)
    b.sense()
    assert not b.flying
    ph.air = True                                                  # you launched it by hand
    look(b)
    ph.events.clear()
    b.act(Command(action="takeover"))                              # G: launched by hand, just take the sticks
    assert b.flying and not any(e[1] == BUTTON_FINGER for e in ph.events)


def test_touch_state_reads_getevent_lines():
    st = phone_mod.TouchState()
    assert not st.feed("add device 1: /dev/input/event3\r\n")
    assert st.feed("/dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   0000005c\r\n")
    assert st.feed("/dev/input/event3: EV_KEY       BTN_TOUCH            DOWN\r\n")
    st.feed("/dev/input/event3: EV_ABS       ABS_MT_TRACKING_ID   ffffffff\r\n")
    assert not st.feed("/dev/input/event3: EV_KEY       BTN_TOUCH            UP\r\n")
    # two fingers (slots), no BTN_TOUCH, no device prefix
    st2 = phone_mod.TouchState()
    st2.feed("EV_ABS ABS_MT_SLOT 00000000"); st2.feed("EV_ABS ABS_MT_TRACKING_ID 00000001")
    st2.feed("EV_ABS ABS_MT_SLOT 00000001"); st2.feed("EV_ABS ABS_MT_TRACKING_ID 00000002")
    st2.feed("EV_ABS ABS_MT_SLOT 00000000")
    assert st2.feed("EV_ABS ABS_MT_TRACKING_ID ffffffff")          # one finger still down
    st2.feed("EV_ABS ABS_MT_SLOT 00000001")
    assert not st2.feed("EV_ABS ABS_MT_TRACKING_ID ffffffff")


def test_button_landing():
    """Landing (SPACE or the fly's own decision) uses the same DJI Fly button and hold as take-off."""
    cfg = load()
    cfg["neo"].update(takeoff_hold_s=0.1, land_wait_s=0.8)
    ph = FakePhone(air=True, hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeover"))
    look(b)
    ph.events.clear()
    b.act(Command(action="land"))
    assert ph.events[:2] == [(1, LEFT_FINGER, 100, 220), (1, RIGHT_FINGER, 540, 220)]   # lets go of the sticks first
    assert b.status.startswith("LANDING")
    t0 = time.time()
    while b.flying and time.time() - t0 < 5:
        b.sense()
        b.act(Command(fwd=0.5))                                      # the cord keeps sending: must be ignored
        time.sleep(0.02)
    assert not b.flying
    assert [e for e in ph.events if e[1] == BUTTON_FINGER] == [(0, BUTTON_FINGER, 60, 40), (1, BUTTON_FINGER, 60, 40),
                                                                (0, BUTTON_FINGER, 320, 150), (1, BUTTON_FINGER, 320, 150)]
    assert not any(e[1] in (LEFT_FINGER, RIGHT_FINGER) and e[0] == 2 for e in ph.events)   # no stick moves while landing


def test_your_finger_takes_the_sticks_then_flyfly_takes_them_back():
    cfg = load()
    cfg["neo"]["resume_after_s"] = 0.2
    ph = FakePhone()
    ph.user_touching, ph.user_touch_last = False, 0.0
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT))
    b.act(Command(action="takeover"))
    ph.user_touching, ph.user_touch_last = True, time.time()        # you touch the phone
    ph.events.clear()
    b.act(Command(fwd=0.6))
    assert b.status == "YOU HAVE THE STICKS" and [e[0] for e in ph.events] == [1, 1]   # flyfly let go
    ph.user_touching, ph.user_touch_last = False, time.time()       # you let go
    ph.events.clear()
    b.act(Command(fwd=0.6))
    assert ph.events == []                                          # waits resume_after_s
    time.sleep(0.25)
    b.act(Command(fwd=0.6))
    assert b.status == "" and [e[0] for e in ph.events][:2] == [0, 0] and ph.events[-1][0] == 2   # pressed again, moving


def test_land_during_button_takeoff_cancels_it():
    cfg = load()
    ph = FakePhone(hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=dict(button=[60, 40], hold=[320, 150])))
    b.act(Command(action="takeoff"))
    t0 = time.time()
    while time.time() - t0 < 1.7:                                  # until it is holding the big button
        b.sense()
        time.sleep(0.02)
    assert b.button_at == (320, 150)
    b.act(Command(action="land"))                                  # SPACE: no take-off after all
    assert b.button_at is None and b.seq_end is None and not b.flying
    for _ in range(5):
        b.sense()
    assert not b.flying


def test_stop_message_says_what_the_neo_does(capsys):
    """Closing flyfly: the message must match what the Neo really does next."""
    cfg = load()
    lay = dict(LAYOUT, takeoff=dict(button=[60, 40], hold=[320, 150]))
    b = NeoBody(cfg, phone=FakePhone(), layout=dict(lay))
    b.close()
    assert "flyfly stopped." in capsys.readouterr().out                    # never flew
    b = NeoBody(cfg, phone=FakePhone(), layout=dict(lay))
    b.act(Command(action="takeover"))
    b.act(Command(action="stop"))                                          # ESC: hovering, you fly it
    b.close()
    assert "the Neo hovers" in capsys.readouterr().out
    b = NeoBody(cfg, phone=FakePhone(air=True), layout=dict(lay))
    b.act(Command(action="takeover"))
    look(b)
    b.act(Command(action="land"))
    b.seq, b._window_wait = [], None                                       # the land button was held long enough
    b.close()
    assert "DJI Fly is landing" in capsys.readouterr().out
    b = NeoBody(cfg, phone=FakePhone(), layout=dict(lay))
    b.act(Command(action="takeoff"))
    b.seq, b._window_wait = [], None                                       # take-off held: it climbs and hovers
    b.close()
    assert "the Neo hovers" in capsys.readouterr().out


# ------------------------------------------------------------------ ground or air: what DJI Fly shows
def test_dji_flys_joysticks_tell_air_from_ground_on_real_screenshots():
    """DJI Fly shows its joysticks only in flight. Stick areas of real screenshots at the size flyfly mirrors
    them (only the white-text pixels are kept): flying -> True, on the ground -> False, for either size of the stick."""
    import os
    d = np.load(os.path.join(os.path.dirname(__file__), "dji_sticks.npz"))
    h, w = d["shape"]
    s = 1280 / 2400
    for R in (168, 215):                                                   # the edge clicked at the ring, or nearer
        lay = dict(left=dict(cx=521 * s, cy=785 * s, r=R * s), right=dict(cx=1784 * s, cy=787 * s, r=R * s))
        for name, want in (("air", True), ("ground", False)):
            m = np.unpackbits(d[name])[:h * w].reshape(h, w).astype(bool)
            img = np.where(m[..., None], 255, 0).astype(np.uint8).repeat(3, 2)
            assert sticks_shown(img, lay) is want
            fingers = [(521 * s + 0.8 * R * s, 785 * s)]                   # flyfly's own white finger dot
            assert sticks_shown(img, lay, fingers) is want


def test_a_take_off_that_did_not_happen_is_noticed():
    """DJI Fly ignored the take-off (a warning window, say). Before, flyfly took the sticks anyway and thought it
    flew; then SPACE pressed the same button and it took off. Now: once more, then it says so and stays on the ground."""
    cfg = load()
    cfg["neo"].update(takeoff_hold_s=0.1, takeoff_wait_s=0.8)
    ph = FakePhone(hold=TO["hold"], takes_off=False)
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeoff"))
    t0, failed = time.time(), False
    while time.time() - t0 < 6 and not failed:
        failed = b.sense()["takeoff_failed"]
        time.sleep(0.02)
    assert failed and not b.flying and b.seq_end is None
    holds = [e for e in button_events(ph) if e[0] == 0 and e[2:] == tuple(TO["hold"])]
    taps = [e for e in button_events(ph) if e[0] == 0 and e[2:] == tuple(TO["button"])]
    assert len(holds) == 2 and len(taps) == 1          # held twice; the window stayed open, so tapped only once
    assert "air" not in b.icons                                            # no wrong picture of the button kept
    assert not b.sense()["takeoff_failed"]                                 # told once
    ph.events.clear()
    b.act(Command(action="land"))                                          # SPACE now: nothing is pressed
    assert button_events(ph) == []


def test_dji_landed_it_by_itself_then_space_does_not_take_off():
    """A real flight: the Neo got stuck and DJI Fly landed it; the fly still thought it flew, and SPACE
    pressed DJI Fly's button, which took off. Now flyfly sees the joysticks go, lets go, and SPACE presses nothing."""
    cfg = load()
    ph = FakePhone(air=True, hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeover"))
    look(b)
    b.act(Command(fwd=0.5))
    assert b.flying
    ph.air = False                                                         # DJI Fly landed it
    t0, landed = time.time(), False
    while time.time() - t0 < 3 and not landed:
        landed = b.sense()["landed_itself"]
        b.act(Command(fwd=0.5))
        time.sleep(0.02)
    assert landed and not b.flying and not b.down                          # fingers off the sticks
    ph.events.clear()
    b.act(Command(action="land"))
    assert button_events(ph) == []
    b.act(Command(action="takeover"))                                      # G on the ground: refused
    assert not b.flying and b.sense()["takeoff_failed"]


def test_space_when_the_screen_cannot_tell_holds_the_throttle_down():
    """No joysticks seen yet, no height read-out: DJI Fly's button could take off, the throttle cannot."""
    cfg = load()
    ph = FakePhone(hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeover"))                                      # nothing seen yet: allowed
    ph.events.clear()
    b.act(Command(action="land"))
    b.act(Command())
    assert button_events(ph) == [] and b.land_until is not None
    assert ph.events[-2][1] == LEFT_FINGER and ph.events[-2][3] == 220 + 50   # throttle fully down


def test_t_after_esc_and_landing_with_the_phone_takes_off_again():
    """ESC, then you landed it with the phone: flyfly used to think it still hovered, so T only took the sticks."""
    cfg = load()
    cfg["neo"].update(takeoff_hold_s=0.1, takeoff_wait_s=0.8)
    ph = FakePhone(air=True, hold=TO["hold"])
    b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
    b.act(Command(action="takeover"))
    look(b)
    b.act(Command(action="stop"))                                          # ESC: it hovers, you fly it
    assert b.in_air
    ph.air = False                                                         # you landed it
    look(b)
    assert not b.in_air
    b.act(Command(action="takeoff"))
    assert b.seq_end is not None                                           # T presses DJI Fly's take-off button


# ------------------------------------------------------------------ DJI Fly's picture freezes (weak Wi-Fi)
class CameraPhone(FakePhone):
    """DJI Fly in flight showing a camera picture that moves (a live camera drifts and has noise) or stands still
    (the Wi-Fi link is failing), while flyfly's finger dots and the read-out keep changing."""

    def __init__(self, plain=False):
        super().__init__(air=True)
        rng = np.random.default_rng(0)
        self.base = np.full((H, W + 40, 3), 128, np.uint8) if plain else \
            cv2.resize(rng.integers(0, 255, (H // 8, (W + 40) // 8, 3), dtype=np.uint8), (W + 40, H),
                       interpolation=cv2.INTER_NEAREST)
        self.moving, self.k, self.rng = True, 0, rng

    def latest(self):
        if self.moving:
            self.k += 1
        x = self.k % 40
        img = self.base[:, x:x + W].copy()
        if self.moving:                                              # camera noise
            img = np.clip(img.astype(int) + self.rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
        draw_dji_sticks(img, LAYOUT)
        cv2.putText(img, f"{time.time() % 10:.1f}m", (20, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        for pid, (x, y) in getattr(self, "dots", {}).items():          # flyfly's own fingers, moving
            cv2.circle(img, (int(x), int(y)), 8, (255, 255, 255), -1)
        return img, time.time()

    def touch(self, action, pid, x, y):
        super().touch(action, pid, x, y)
        self.dots = getattr(self, "dots", {})
        if action == 1:
            self.dots.pop(pid, None)
        else:
            self.dots[pid] = (x, y)



def test_a_frozen_dji_picture_makes_the_fly_hover():
    """DJI Fly's picture froze, then the Neo disconnected (a real flight). The phone screen still updated, so the
    fly flew on, blind: a still picture shows nothing coming. Now it hovers until the picture moves again."""
    from flyfly.cord import Cord
    ph = CameraPhone()
    b = NeoBody(load(), phone=ph, layout=dict(LAYOUT))
    b.act(Command(action="takeover"))
    t0 = time.time()
    while time.time() - t0 < 1.0:
        s = b.sense()
        b.act(Command(fwd=0.5, yaw_rate=20))                        # its finger dots move all the time
        time.sleep(0.02)
    assert not s["video_frozen"]
    ph.moving = False                                               # the Wi-Fi link fails: the picture stands still
    t0, frozen = time.time(), False
    while time.time() - t0 < 2.0 and not frozen:
        frozen = b.sense()["video_frozen"]
        b.act(Command(fwd=0.5, yaw_rate=20))
        time.sleep(0.02)
    assert frozen and FROZEN_AFTER_S < time.time() - t0 < FROZEN_AFTER_S + 0.6
    cord = Cord(load(), None, mode="reflex")
    cord.state, cord.flight_start = "FLY", 0.0
    cmd, info = cord.tick(dict(flying=True, yaw=0.0, height=1.5, frame_age=0.0, video_frozen=True),
                          dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False), 0.05)
    assert info["no_video"] and cmd.as_tuple() == (0.0, 0.0, 0.0, 0.0)  # hover
    ph.moving = True                                                # it comes back
    look(b, 0.5)
    assert not b.sense()["video_frozen"]


def test_a_plain_picture_is_not_taken_for_a_frozen_one():
    """Hovering in front of a white wall: nothing in the picture can show change. Not 'frozen' (or it would hover
    there for ever)."""
    ph = CameraPhone(plain=True)
    b = NeoBody(load(), phone=ph, layout=dict(LAYOUT))
    b.act(Command(action="takeover"))
    t0 = time.time()
    while time.time() - t0 < 1.5:
        assert not b.sense()["video_frozen"]
        b.act(Command(fwd=0.2))
        time.sleep(0.02)


def test_take_off_waits_for_dji_flys_window():
    """'Take-off sometimes works, sometimes not': the big button was pressed a fixed 1.5 s after the tap. When DJI
    Fly's window came later, the press began on the picture and did not count. Now flyfly waits for the window."""
    cfg = load()
    cfg["neo"].update(takeoff_hold_s=0.1, takeoff_wait_s=0.8)
    for after in (0.2, 2.2):                                               # the window opens quickly / slowly
        ph = FakePhone(hold=TO["hold"], window_after=after)
        b = NeoBody(cfg, phone=ph, layout=dict(LAYOUT, takeoff=TO))
        b.act(Command(action="takeoff"))
        t0 = time.time()
        while not b.flying and time.time() - t0 < 6:
            b.sense()
            time.sleep(0.02)
        assert b.flying, after                                             # took off, first try
        assert len([e for e in button_events(ph) if e[0] == 0 and e[2:] == tuple(TO["hold"])]) == 1
