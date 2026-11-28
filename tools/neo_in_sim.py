"""Fly the DJI Neo code path in the Webots forest: a pretend phone shows the drone camera like DJI Fly
(camera picture + two joysticks drawn on top) and turns flyfly's finger touches back into stick commands.
Tests everything the Neo mode does without telemetry: no gyro, height or heading from the drone.

DJI Fly's numbers (height, distance from home) are not drawn on the pretend screen; instead the pretend
read-out gives the simulator's true values the way DJI Fly shows them (0.1 m steps, 5 times a second), so the
way they are used can be tested. The digit reading itself is tested in tests/test_hud.py.
NEO_READOUT=0: no read-out (as before DJI Fly's numbers were read). NEO_DISTANCE=0: height only (indoors).

    (Webots running with webots/worlds/forest.wbt)  uv run python tools/neo_in_sim.py MINUTES [seed]
"""
import json
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from flyfly import config                                           # noqa: E402
from flyfly.__main__ import apply_block                             # noqa: E402
from flyfly.app import run, SimTest                                 # noqa: E402
from flyfly.cord import Command                                     # noqa: E402
from flyfly.hud import HudFilter                                    # noqa: E402
from flyfly.neo import NeoBody, draw_dji_sticks                     # noqa: E402
from flyfly.phone import ACTION_UP                                  # noqa: E402
from flyfly.sim import SimBody                                      # noqa: E402

SW, SH = 960, 432                                                   # phone screen (landscape)
# camera picture keeps the simulator camera's 4:3 shape (576 x 432), centred, like DJI Fly letterboxing
LAYOUT = dict(screen=[SW, SH], left=dict(cx=130, cy=330, r=70), right=dict(cx=830, cy=330, r=70), picture=[192, 0, 768, 432])


class SimPhone:
    """Looks like phone.Phone to NeoBody."""

    def __init__(self, sim, nc):
        self.sim, self.nc = sim, nc
        self.size, self.running = (SW, SH), True
        self.fingers = {}
        self.sense = None

    def latest(self):
        s = self.sim.sense()                                        # one 50 ms simulation step per frame
        self.sense = s
        screen = np.zeros((SH, SW, 3), np.uint8)
        x0, y0, x1, y1 = LAYOUT["picture"]
        if s["frame"] is not None:
            screen[y0:y1, x0:x1] = cv2.resize(s["frame"], (x1 - x0, y1 - y0))
        for k in ("left", "right"):                                 # joystick rings (part of the picture's edge)
            L = LAYOUT[k]
            cv2.circle(screen, (L["cx"], L["cy"]), L["r"], (200, 200, 200), 2)
        if s.get("flying"):                                         # DJI Fly shows its labels only in flight
            draw_dji_sticks(screen, LAYOUT, ring=False)             # (outside the camera picture)
        for pid, (x, y) in self.fingers.items():
            cv2.circle(screen, (int(x), int(y)), 18, (255, 255, 255), -1)
        return screen, s["t"]                                       # simulator time, like everything else here

    def touch(self, action, pid, x, y):
        if action == ACTION_UP:
            self.fingers.pop(pid, None)
        else:
            self.fingers[pid] = (x, y)
        self.sim.act(self._command())

    def _command(self):
        """Joystick knob positions -> what DJI Fly would make the drone do (mode 2)."""
        nc, dz = self.nc, self.nc["deadzone"]
        def defl(v):                                                # undo the dead-zone lift
            return 0.0 if abs(v) <= dz else np.sign(v) * (abs(v) - dz) / (1 - dz)
        L, R = LAYOUT["left"], LAYOUT["right"]
        lx = ly = rx = ry = 0.0
        for (x, y) in self.fingers.values():
            if abs(x - L["cx"]) < 2 * L["r"]:
                lx, ly = (x - L["cx"]) / L["r"], (L["cy"] - y) / L["r"]
            else:
                rx, ry = (x - R["cx"]) / R["r"], (R["cy"] - y) / R["r"]
        return Command(fwd=defl(ry) * nc["full_stick_mps"], right=defl(rx) * nc["full_stick_mps"],
                       up=defl(ly) * nc["full_stick_up_mps"], yaw_rate=defl(lx) * nc["full_stick_yaw_dps"])

    def close(self):
        self.running = False


class NeoSimBody(NeoBody):
    realtime = False

    def now(self):                                                  # the simulator's clock, not the wall clock:
        return self.sim.sv.getTime()                                # the Neo code adds up its commands over time

    def __init__(self, cfg, sim):
        self.sim = sim
        super().__init__(cfg, phone=SimPhone(sim, cfg["neo"]), layout=json.loads(json.dumps(LAYOUT)))

    def sense(self):
        s = super().sense()
        s["pos"] = self.phone.sense["pos"]
        if os.environ.get("TRUE_GYRO"):                             # diagnostic: use the simulator's gyro
            for k in ("yaw_rate", "pitch_rate", "roll_rate"):
                s[k] = self.phone.sense[k]
        s["t"] = self.phone.sense["t"]
        if self.sim.just_reset:                                     # crash -> simulator put it back home, hovering
            self.height = 1.2
            self.hud_filter = HudFilter()                           # the read-out jumps: start again
            s["home_dist"] = None                                   # (this reading is from before the jump)
        return s

    def _read_hud(self, screen):
        """The pretend DJI Fly read-out: the simulator's true height and distance from the take-off point."""
        s = self.phone.sense
        if s is None or os.environ.get("NEO_READOUT", "1") == "0":
            return None
        (hx, hy, hz), _ = self.sim.home_pose
        x, y, z = s["pos"]
        d = round(math.hypot(x - hx, y - hy), 1) if os.environ.get("NEO_DISTANCE", "1") != "0" else None
        return dict(height=round(max(0.0, z - hz), 1), distance=d, climb=0.0, speed=0.0)

    def act(self, cmd):
        if cmd.action == "land":                                    # the simulated Neo really lands when held down
            self.sim.act(Command(action="land"))
        super().act(cmd)

    @property
    def crashes(self):
        return self.sim.crashes

    @property
    def just_reset(self):
        return self.sim.just_reset

    @property
    def swats(self):
        return self.sim.swats


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 3
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    cfg = apply_block(config.load(), "neo_keep")                    # same settings as `flyfly neo`
    cfg["fruit"]["search"] = True                                   # ...but test the fruit following too
    cfg["sound"]["enabled"] = False
    cfg["neo"]["hfov_deg"] = 82.6                                   # the simulator camera, not the Neo's 117.6
    cfg["landing"]["enabled"] = False
    cfg["rest"]["auto_takeoff"] = False
    sim = SimBody(cfg["brain"]["tick_ms"])
    sim.stabilize_camera = True                                     # the Neo's camera is stabilized (gimbal + EIS)
    sim.act(Command(action="takeoff"))                              # you launch it by hand ...
    for _ in range(140):
        s = sim.sense()
        sim.act(Command(up=min(0.6, max(0.0, 1.2 - s["height"]))))
    body = NeoSimBody(cfg, sim)
    sim.reseed(seed)
    test = SimTest(sim, minutes, seed)

    cord_holder = {}
    orig_step = test.step

    def step(s, cord, info):                                        # ... then press T
        if not cord_holder:
            cord.key("t")
            cord_holder["done"] = True
        orig_step(s, cord, info)
    test.step = step
    cfg["flight"]["takeoff_countdown"] = 0
    stats = run(body, cfg, "brain", show=False, test=test, seed=seed)
    r = test.report(stats, "brain (DJI Neo mode)")
    r.pop("trace")
    print(json.dumps(r, indent=1))
    os.makedirs("results", exist_ok=True)
    json.dump(r, open(f"results/neo_in_sim_seed{seed}.json", "w"), indent=1)
