"""The app's parts that need no screen: brain map, the Neo setup flow, the worker's window link."""
import json
import types

import numpy as np

from flyfly.brain import Brain
from flyfly.brainmap import BrainMap
from flyfly.cord import Command


def test_brain_map_lights_up_where_the_neurons_fire():
    bm, br = BrainMap(), Brain()
    assert bm.rgba().shape == (bm.height, bm.width, 4)
    assert len(bm.legend()) >= 12 and bm.used.sum() > 50
    for _ in range(20):                                   # quiet brain
        br.run(50)
        bm.update(br.last_counts, 50)
    quiet = bm.level.copy()
    br.set_input("loom_L", 80.0)                          # something looms on the left
    for _ in range(20):
        br.run(50)
        bm.update(br.last_counts, 50)
    lit = [bm.region_names[i] for i in np.argsort(bm.level - quiet)[::-1][:12]]
    assert bm.level.max() > 0.5 and quiet.max() < 0.3
    assert any(n.startswith(("LO", "PVLP", "AVLP", "LOP", "PLP")) for n in lit)   # the visual looming pathway


class FakePhone:
    def __init__(self, serial=None, **kw):
        self.size, self.events = (960, 432), []
        self.touch_error = None

    def latest(self):
        return np.zeros((432, 960, 3), np.uint8), 0.0

    def touch(self, action, pid, x, y):
        self.events.append((action, pid, round(x), round(y)))

    def close(self):
        pass


class FakeScreen:
    """Answers the setup's prompts like a person clicking in the app."""

    def __init__(self):
        self.clicks, self.ignored = [], False
        self.steps = iter([(130, 330), (200, 330), (830, 330), (900, 330), (192, 0), (768, 432)])

    def show(self, img, lines):
        p = lines[0]
        if p[1:4] == "/6 ":
            self.clicks.append(next(self.steps))
        elif p.startswith("Click every DJI Fly button"):
            if not self.ignored:
                self.clicks.append((700, 60))
                self.ignored = True
            else:
                return 13
        elif p.startswith("Take-off"):
            self.clicks.append((60, 40))
        elif p.startswith("Click the CENTRE of the big"):
            self.clicks.append((480, 150))
        elif p.startswith(("Now close", "Green")):
            return 13
        return 255


def test_neo_setup_flow_saves_everything(monkeypatch, tmp_path):
    from flyfly import neo_setup
    phones = []
    monkeypatch.setattr(neo_setup, "Phone", lambda *a, **k: phones.append(FakePhone()) or phones[-1])
    monkeypatch.setattr(neo_setup, "LAYOUT_FILE", str(tmp_path / "neo_layout.json"))
    monkeypatch.setattr(neo_setup.time, "sleep", lambda s: None)
    neo_setup.setup(screen=FakeScreen())
    lay = json.load(open(tmp_path / "neo_layout.json"))
    assert lay["left"]["cx"] == 130 and round(lay["left"]["r"]) == 70 and lay["picture"] == [192, 0, 768, 432]
    assert len(lay["ignore"]) == 1 and lay["takeoff"] == dict(button=[60.0, 40.0], hold=[480.0, 150.0])
    assert [e[:1] + e[2:] for e in phones[0].events] == [(0, 60, 40), (1, 60, 40)]   # opened the take-off window once


class FakeConn:
    def __init__(self, incoming=()):
        self.sent, self.incoming = [], list(incoming)

    def send(self, m):
        self.sent.append(m)

    def poll(self):
        return bool(self.incoming)

    def recv(self):
        return self.incoming.pop(0)


def test_worker_window_link_applies_switches_and_sends_frames():
    from flyfly.worker import FlightUI
    prefs = dict(self_landing=False, fruit=False, sound=False, record=False, speed=50)
    conn = FakeConn([("key", "t"), ("prefs", {"fruit": True, "speed": 150})])
    ui = FlightUI(conn, prefs)
    rec = types.SimpleNamespace(on=False, toggle=lambda: None)
    cord = types.SimpleNamespace(self_landing=True)
    eyes = types.SimpleNamespace(fruit_search=True)
    br = Brain()
    br.run(50)
    ui.attach(cord=cord, eyes=eyes, sound=types.SimpleNamespace(enabled=True), rec=rec, brain=br,
              body=types.SimpleNamespace(status=""), cfg={})
    assert cord.self_landing is False and eyes.fruit_search is False and ui.speed() == 0.5
    assert ui.show(None) == "t"                            # your command comes through
    assert eyes.fruit_search is True and ui.speed() == 1.5  # switch flipped in the app
    info = dict(state="FLY", rates={"DNa02_L": 10.0}, inputs={}, home=(1.0, 2.0, 2.2), psi=0.0)
    ui.draw(np.zeros((240, 320, 3), np.uint8), None, info, Command(fwd=0.5), 9.0)
    kind, f = conn.sent[-1]
    assert kind == "frame" and f["view"].shape == (480, 640, 3) and f["state"] == "FLY" and f["cmd"][0] == 0.5
    assert f["levels"] is not None and len(f["levels"]) == len(ui.map.level)


def test_drone_readout_values_line_up():
    from flyfly.gui import drone_values, DRONE_BLANK
    for f in (dict(cmd=(-0.5, 0.6, -0.8, -90), home=(0, 0, 12.4), crashes=3, compute_ms=62, recording=False),
              dict(cmd=(1.2, -0.01, 0.12, 5), home=(0, 0, 1234.0), crashes=None, compute_ms=1500, recording=True)):
        v = drone_values(f)
        assert {len(s) for s in v.values()} == {9}           # same width: numbers and units line up
    assert {len(s) for s in DRONE_BLANK.values()} == {9}


def test_lesion_from_the_app_silences_neurons_in_flight_and_heals():
    from flyfly.worker import FlightUI
    prefs = dict(self_landing=True, fruit=True, sound=False, record=False, speed=100, lesion="giant_fibre")
    conn = FakeConn()
    ui = FlightUI(conn, prefs)
    br = Brain()
    parts = dict(cord=types.SimpleNamespace(self_landing=True), eyes=types.SimpleNamespace(fruit_search=True),
                 sound=types.SimpleNamespace(enabled=False), rec=types.SimpleNamespace(on=False, toggle=lambda: None),
                 brain=br, body=types.SimpleNamespace(status="", realtime=False), cfg={})
    ui.attach(**parts)
    gf = np.r_[br.groups["GF_L"], br.groups["GF_R"]]
    assert br.dead[gf].all() and br.dead.sum() == 2
    assert conn.sent[-1] == ("event", "WARN", "lesion: Giant fibre: no escape")
    info = dict(state="FLY", rates={}, inputs={}, home=(0.0, 0.0, 0.0), psi=0.0)
    ui.draw(np.zeros((240, 320, 3), np.uint8), None, info, Command(), 9.0)
    assert [m for m in conn.sent if m[0] == "frame"][-1][1]["state"] == "FLY  lesion: Giant fibre"
    conn.incoming.append(("prefs", {"lesion": "none"}))                 # healed in flight
    ui.show(None)
    assert not br.dead.any() and conn.sent[-1][2] == "lesion removed: brain intact"


def test_dangerous_lesion_is_refused_on_a_real_drone():
    from flyfly.worker import FlightUI
    prefs = dict(self_landing=True, fruit=True, sound=False, record=False, speed=100, lesion="obstacle")
    ui = FlightUI(FakeConn(), prefs)
    br = Brain()
    ui.attach(cord=types.SimpleNamespace(self_landing=True), eyes=types.SimpleNamespace(fruit_search=True),
              sound=types.SimpleNamespace(enabled=False), rec=types.SimpleNamespace(on=False, toggle=lambda: None),
              brain=br, body=types.SimpleNamespace(status="", realtime=True), cfg={})
    assert not br.dead.any() and ui.lesion == "none"


def test_cli_refuses_a_dangerous_lesion_on_the_neo():
    import pytest
    from flyfly.__main__ import main
    with pytest.raises(SystemExit, match="simulator only"):
        main(["neo", "--lesion", "obstacle"])
