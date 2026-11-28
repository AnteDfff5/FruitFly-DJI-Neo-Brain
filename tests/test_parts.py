"""Real-drone code against a fake drone, recorder and sound files (no hardware needed)."""
import os
import sys
import types
import time
import numpy as np
from flyfly.config import load
from flyfly.cord import Command


class FakeTello:
    def __init__(self):
        self.rc, self.calls = None, []
    def connect(self): self.calls.append("connect")
    def get_battery(self): return 80
    def streamoff(self): pass
    def streamon(self): pass
    def get_current_state(self): return {"yaw": 90, "pitch": 1, "roll": -2, "tof": 120, "h": 110, "bat": 80}
    def takeoff(self): self.calls.append("takeoff")
    def land(self): self.calls.append("land")
    def emergency(self): self.calls.append("emergency")
    def send_rc_control(self, *a): self.rc = a
    def end(self): pass


def test_drone_body_with_fake_tello(monkeypatch):
    fake = types.ModuleType("djitellopy")
    fake.Tello = FakeTello
    monkeypatch.setitem(sys.modules, "djitellopy", fake)
    from flyfly import drone
    monkeypatch.setattr(drone.DroneBody, "_video", lambda self: None)
    b = drone.DroneBody(load())
    s = b.sense()
    assert abs(s["height"] - 1.2) < 1e-6 and abs(s["yaw"] + np.pi / 2) < 1e-6 and s["battery"] == 80
    b.act(Command(action="takeoff"))
    time.sleep(0.2)
    assert b.flying and "takeoff" in b.t.calls
    b.act(Command(fwd=0.6, right=-0.2, up=0.1, yaw_rate=45))
    assert b.t.rc == (-10, 30, 5, 45)              # (left/right, fwd/back, up/down, yaw) stick units
    b.act(Command(action="stop"))
    assert "emergency" in b.t.calls and not b.flying


def test_recorder_writes_video_and_csv(tmp_path):
    from flyfly.recorder import Recorder
    r = Recorder(str(tmp_path))
    r.start()
    info = dict(state="FLY", home=(0, 0, 0), events=[], inputs={"fruit_L": 1.0}, rates={"DNa02_L": 2.0})
    for i in range(5):
        r.write(np.zeros((120, 160, 3), np.uint8), info, Command(fwd=0.5), i * 0.05)
    r.stop()
    d = os.path.join(str(tmp_path), os.listdir(str(tmp_path))[0])
    assert os.path.getsize(os.path.join(d, "flight.csv")) > 0 and os.path.exists(os.path.join(d, "flight.mp4"))


def test_sound_files():
    from flyfly.sound import Sound
    s = Sound(enabled=False)
    assert all(os.path.getsize(f) > 1000 for f in s.files.values())
    s.play("fruit")                                  # disabled: must not fail
    assert s.toggle() is True


def test_driven_neurons_fire_a_little_below_the_drive():
    """Documented in brain.py: input spikes go through g, so 20 Hz drive gives ~19 Hz and 80 Hz ~65 Hz."""
    from flyfly.brain import Brain
    b = Brain()
    for hz, lo, hi in ((20, 17.5, 20.0), (80, 60.0, 70.0)):
        b.reset()
        b.set_input("fruit_L", hz)
        c = b.run_counts(2000)
        rate = c[b.groups["fruit_L"]].sum() / (len(b.groups["fruit_L"]) * 2.0)
        assert lo < rate < hi


class _Clock:
    def __init__(self):
        self.t = 100.0


def test_real_drone_uses_real_time(monkeypatch):
    """A real drone does not wait: the loop uses measured time, the eyes the time between two pictures,
    and a picture that has not changed is not looked at twice."""
    import numpy as np
    from flyfly import app as app_mod
    from flyfly.config import load
    from flyfly.cord import Command
    clock = _Clock()
    monkeypatch.setattr(app_mod.time, "perf_counter", lambda: clock.t)
    monkeypatch.setattr(app_mod.time, "sleep", lambda s: None)
    seen = dict(eyes=[], ticks=[])

    class FakeEyes:
        def __init__(self, *a):
            self.prev, self.exp, self.fruit_search = None, np.zeros(3), True

        def __call__(self, frame, dt, *rates):
            seen["eyes"].append(round(dt, 3))
            return dict(fruit=None, exp_L=0.0, exp_C=0.0, exp_R=0.0, blank=False, yaw_rate=0.5)

    class FakeCord:
        def __init__(self, *a, **k):
            self.speed_scale = 1.0

        def tick(self, s, ev, dt):
            seen["ticks"].append(round(dt, 3))
            return Command(), dict(state="FLY", events=[], home=(0, 0, 0), inputs={}, rates={})

    monkeypatch.setattr(app_mod, "Eyes", FakeEyes)
    monkeypatch.setattr(app_mod, "Cord", FakeCord)
    frame = np.zeros((24, 32, 3), np.uint8)
    # (how long the loop takes, time stamp of the newest picture): a slow loop and a repeated picture
    steps = [(0.05, 1.000), (0.05, 1.033), (0.08, 1.100), (0.05, 1.100), (0.05, 1.166)]

    class Body:
        realtime, hfov_deg, n = True, 80.0, 0

        def sense(self):
            took, ft = steps[self.n]
            self.n += 1
            clock.t += took
            return dict(t=self.n * 0.05, frame=frame, frame_time=ft, frame_age=0.0, flying=True)

        def act(self, cmd):
            pass

        def turned(self, rate, dt):                                 # no gyro: the heading follows the picture
            seen.setdefault("turned", []).append((rate, round(dt, 3)))

        def close(self):
            pass

    app_mod.run(Body(), load(), control="reflex", show=False, seconds=0.25)
    assert seen["ticks"] == [0.05, 0.05, 0.05, 0.08, 0.05]          # the slow loop (80 ms) is counted in full
    assert seen["eyes"] == [0.05, 0.033, 0.067, 0.066]              # 4 pictures, real gaps; the repeat is skipped
    assert seen["turned"] == [(0.5, 0.05), (0.5, 0.033), (0.5, 0.067), (0.5, 0.066)]   # once per new picture


def test_recording_plays_at_real_speed(tmp_path):
    """A loop that is sometimes slow (80 ms) and sometimes fast (30 ms): the video still has 20 pictures per
    second of flight, so it plays at the real speed."""
    import cv2
    from flyfly.recorder import Recorder
    r = Recorder(str(tmp_path))
    r.start()
    info = dict(state="FLY", home=(0, 0, 0), events=[], inputs={}, rates={})
    t = 0.0
    for k in range(60):
        r.write(np.zeros((120, 160, 3), np.uint8), info, Command(), t)
        t += 0.08 if k % 2 else 0.03
    r.stop()
    d = os.path.join(str(tmp_path), os.listdir(str(tmp_path))[0])
    n = int(cv2.VideoCapture(os.path.join(d, "flight.mp4")).get(cv2.CAP_PROP_FRAME_COUNT))
    assert abs(n - t * 20) <= 2


def test_recording_keeps_the_eyes_columns_also_before_the_first_picture(tmp_path):
    """flight.csv has what the eyes saw (obstacle signal per side, the turn measured from the picture): to see
    why a real drone keeps dodging. The columns are there from the first row, empty until the first picture."""
    import csv
    from flyfly.cord import Command
    from flyfly.recorder import Recorder
    r = Recorder(root=str(tmp_path))
    r.toggle()
    base = dict(state="FLY", home=(0.0, 0.0, 0.0), events=[], inputs={}, rates={})
    r.write(None, dict(base), Command(), 0.0)                                  # no picture yet
    r.write(None, dict(base, eyes=dict(exp_L=0.9, exp_C=0.1, exp_R=0.0, blank=False, fruit=False, seen_turn=-35.0),
                       sense=dict(home_dist=4.2, video_frozen=False), height=1.4), Command(yaw_rate=-30), 0.05)
    r.stop()
    rows = list(csv.DictReader(open(next(tmp_path.glob("*/flight.csv")))))
    assert rows[0]["exp_L"] == "" and rows[1]["exp_L"] == "0.9" and rows[1]["seen_turn"] == "-35.0"
    assert rows[1]["home_dist"] == "4.2" and rows[1]["height"] == "1.4"
