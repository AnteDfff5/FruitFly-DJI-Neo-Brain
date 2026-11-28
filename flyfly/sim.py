"""Webots simulator body: a DJI Mavic 2 Pro in webots/worlds/forest.wbt or house.wbt.

Start Webots with one of those worlds, then `uv run flyfly sim`. This program is the drone's
"extern" controller: it steps the simulation, runs a small autopilot (the drone's own
stabiliser, like the Tello's) and gives the fly the camera image.

Also (supervisor powers): show/hide the red fruit, throw a swatter at the drone, count crashes.
"""
import math
import os
import sys
import numpy as np

from .cord import Command


def _webots_candidates():
    home = os.environ.get("WEBOTS_HOME")
    c = [home] if home else []
    if sys.platform == "win32":
        for base in (os.environ.get("LOCALAPPDATA"), os.environ.get("ProgramFiles"),
                     os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramW6432"), r"C:\Program Files"):
            if base:
                c += [os.path.join(base, "Programs", "Webots"), os.path.join(base, "Webots")]
    elif sys.platform == "darwin":
        c += ["/Applications/Webots.app", os.path.expanduser("~/Applications/Webots.app")]
    else:
        c += ["/usr/local/webots", "/opt/webots", "/usr/share/webots", "/snap/webots/current/usr/share/webots",
              os.path.expanduser("~/webots")]
    return c


def _find_webots():
    tried = []
    for c in _webots_candidates():
        if not c:
            continue
        tried.append(c)
        for sub in ("lib/controller/python", "Contents/lib/controller/python"):
            p = os.path.join(c, sub)
            if os.path.isdir(p):
                os.environ["WEBOTS_HOME"] = c
                if p not in sys.path:
                    sys.path.insert(0, p)
                if sys.platform == "win32":          # the controller DLL needs Webots' own DLL folders
                    for d in ("lib/controller", "msys64/mingw64/bin", "msys64/mingw64/bin/cpp"):
                        dd = os.path.join(c, d)
                        if os.path.isdir(dd):
                            os.add_dll_directory(dd)
                            os.environ["PATH"] = dd + os.pathsep + os.environ.get("PATH", "")
                return c
    raise SystemExit("Webots not found. Looked in:\n  " + "\n  ".join(tried) +
                     "\nFind the Webots folder that contains lib/controller/python and run:\n"
                     "  Windows PowerShell:  $env:WEBOTS_HOME=\"<that folder>\"\n"
                     "  Mac / Linux:         export WEBOTS_HOME=<that folder>\n"
                     "or start with:  uv run flyfly sim --webots \"<that folder>\"")


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class SimBody:
    """Same interface as the real drone (drone.py): sense(), act(cmd), close()."""
    realtime = False                     # the simulation waits for us, so no sleeping needed

    # Mavic 2 Pro stabiliser constants from the Webots example controller
    K_VERTICAL_THRUST, K_VERTICAL_OFFSET, K_VERTICAL_P = 68.5, 0.6, 3.0
    K_ROLL_P, K_PITCH_P = 50.0, 30.0
    K_V_FF, K_V_P = 3.0, 2.0              # our velocity loop on top (tuned in Webots, see README)
    K_ROLL_SCALE = 2.0                    # roll is stiffer than pitch in this model (50 vs 30)
    PITCH_CLAMP, ROLL_CLAMP = 4.0, 5.0
    TILT_SLEW = 25.0                      # max change of tilt command per second (avoids wobble)
    K_RATE_D = 6.0                        # more rate damping than the example (1.0)
    K_YAW_FF, K_YAW_P = 0.8, 1.0

    def __init__(self, tick_ms=50):
        _find_webots()
        from controller import Supervisor           # noqa: imported after the path is set
        self.sv = Supervisor()
        self.dt_ms = int(self.sv.getBasicTimeStep())
        self.steps = max(1, round(tick_ms / self.dt_ms))
        d = self.sv.getDevice
        self.cam = d("camera")
        self.cam.enable(self.dt_ms * self.steps)
        self.imu, self.gps, self.gyro = d("inertial unit"), d("gps"), d("gyro")
        for s in (self.imu, self.gps, self.gyro):
            s.enable(self.dt_ms)
        self.motors = [d("front left propeller"), d("front right propeller"),
                       d("rear left propeller"), d("rear right propeller")]
        for m in self.motors:
            m.setPosition(float("inf"))
            m.setVelocity(0.0)
        self.stabilize_camera = False             # True: gimbal keeps the camera level (like the DJI Neo)
        self.cam_pitch_sign = self.cam_roll_sign = -1.0
        self.gimbal = {}
        for name, pos in (("camera pitch", 0.05), ("camera roll", 0.0), ("camera yaw", 0.0)):
            try:
                d(name).setPosition(pos)
                self.gimbal[name] = d(name)
            except Exception:
                pass
        self.hfov_deg = math.degrees(self.cam.getFov())
        self.node = self.sv.getSelf()
        self.node.enableContactPointsTracking(self.dt_ms, True)
        self.fruit = self.sv.getFromDef("FRUIT")
        self.swatter = self.sv.getFromDef("SWATTER")
        self.home_pose = (list(self.node.getField("translation").getSFVec3f()),
                          list(self.node.getField("rotation").getSFRotation()))
        self.motors_on = False
        self.landing = False
        self.takeoff_time = 0.0
        self.pd = self.rd = 0.0
        self.target_alt = 0.0
        self.cmd = Command()
        self.crashes = 0
        self.crash_log = []
        self.just_reset = False
        self.swat = None
        self.swats = []                       # results: True = dodged
        self.fruit_vel = np.zeros(3)
        self.fruit_visible = False
        self.rng = np.random.default_rng()        # where the ball drifts and the swatter comes from (see reseed)
        self.sv.step(self.dt_ms)

    def reseed(self, seed):
        """The same seed gives the same ball and swatter moves: a flight can be repeated exactly."""
        self.rng = np.random.default_rng(seed + 777)

    # -------------------------------------------------------------- the drone's own autopilot
    def _autopilot(self):
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        if self.stabilize_camera and self.gimbal:
            self.gimbal["camera pitch"].setPosition(0.05 + self.cam_pitch_sign * pitch)
            self.gimbal["camera roll"].setPosition(self.cam_roll_sign * roll)
        gx, gy, gz = self.gyro.getValues()
        alt = self.gps.getValues()[2]
        vx, vy, _ = self.gps.getSpeedVector()
        if not self.motors_on:
            for m in self.motors:
                m.setVelocity(0.0)
            return
        dt = self.dt_ms / 1000.0
        c = self.cmd
        if self.landing:
            self.target_alt -= 0.4 * dt
            if alt < 0.12:
                self.motors_on, self.landing = False, False
                return
        else:
            # follow the up/down speed command; never let the target run away from the real height
            self.target_alt = clamp(self.target_alt + c.up * dt, max(0.3, alt - 0.3), min(4.0, alt + 0.3))
        # velocity in the drone's frame
        v_fwd = vx * math.cos(yaw) + vy * math.sin(yaw)
        v_left = -vx * math.sin(yaw) + vy * math.cos(yaw)
        kf, kp = self.K_V_FF, self.K_V_P
        pitch_dist = clamp(-(kf * c.fwd + kp * (c.fwd - v_fwd)), -self.PITCH_CLAMP, self.PITCH_CLAMP)          # negative = forward
        roll_dist = clamp(self.K_ROLL_SCALE * (kf * -c.right + kp * (-c.right - v_left)), -self.ROLL_CLAMP, self.ROLL_CLAMP)  # negative = right
        ccw = -math.radians(c.yaw_rate)
        yaw_dist = clamp(self.K_YAW_FF * ccw + self.K_YAW_P * (ccw - gz), -2.0, 2.0)
        # change tilt commands smoothly (sudden reversals make this model wobble and flip)
        step = self.TILT_SLEW * dt
        self.pd = clamp(pitch_dist, self.pd - step, self.pd + step)
        self.rd = clamp(roll_dist, self.rd - step, self.rd + step)
        roll_in = self.K_ROLL_P * clamp(roll, -1, 1) + self.K_RATE_D * gx + self.rd
        pitch_in = self.K_PITCH_P * clamp(pitch, -1, 1) + self.K_RATE_D * gy + self.pd
        diff = clamp(self.target_alt - alt + self.K_VERTICAL_OFFSET, -1, 1)
        vert = self.K_VERTICAL_P * diff ** 3
        T = self.K_VERTICAL_THRUST + vert
        fl = T - yaw_dist + pitch_in - roll_in
        fr = T + yaw_dist + pitch_in + roll_in
        rl = T + yaw_dist - pitch_in - roll_in
        rr = T - yaw_dist - pitch_in + roll_in
        self.motors[0].setVelocity(fl)
        self.motors[1].setVelocity(-fr)
        self.motors[2].setVelocity(-rl)
        self.motors[3].setVelocity(rr)

    # -------------------------------------------------------------- interface used by the app
    def sense(self):
        self.just_reset = False
        for _ in range(self.steps):
            self._autopilot()
            self._move_props()
            if self.sv.step(self.dt_ms) == -1:
                raise SystemExit("Webots closed")
            self._check_crash()
        img = self.cam.getImage()
        frame = None
        if img:
            frame = np.frombuffer(img, np.uint8).reshape(self.cam.getHeight(), self.cam.getWidth(), 4)[..., :3].copy()
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        gx, gy, gz = self.gyro.getValues()
        alt = self.gps.getValues()[2]
        vx, vy, _ = self.gps.getSpeedVector()
        return dict(t=self.sv.getTime(), frame=frame, frame_age=0.0, height=alt, yaw=yaw,
                    yaw_rate=-gz, pitch_rate=-gy, roll_rate=gx, vel_world=(vx, vy), battery=None,
                    flying=self.motors_on and alt > 0.15, pos=self.gps.getValues())

    def act(self, cmd):
        if cmd.action in ("takeoff", "takeover"):
            self.motors_on, self.landing = True, False
            self.target_alt = max(self.gps.getValues()[2], 0.3)
            self.takeoff_time = self.sv.getTime()
        elif cmd.action == "land":
            self.landing = True
        elif cmd.action == "stop":
            self.motors_on, self.landing = False, False
        self.cmd = cmd

    def close(self):
        pass

    # -------------------------------------------------------------- simulator extras
    def drone_pose(self):
        p = np.array(self.gps.getValues())
        yaw = self.imu.getRollPitchYaw()[2]
        return p, yaw

    def show_fruit(self, on=None, dist=2.5, angle_deg=0.0, height=None, drift=0.15):
        """Put the red ball in front of the drone (on=True), or hide it."""
        if self.fruit is None:
            return
        on = (not self.fruit_visible) if on is None else on
        f = self.fruit.getField("translation")
        if on:
            p, yaw = self.drone_pose()
            a = yaw - math.radians(angle_deg)
            z = height if height is not None else max(0.8, p[2])
            f.setSFVec3f([p[0] + dist * math.cos(a), p[1] + dist * math.sin(a), z])
            ang = self.rng.uniform(0, 2 * np.pi)
            self.fruit_vel = np.array([drift * math.cos(ang), drift * math.sin(ang), 0.0])
        else:
            f.setSFVec3f([0, 0, -20])
        self.fruit_visible = on

    def fruit_pos(self):
        return np.array(self.fruit.getField("translation").getSFVec3f()) if self.fruit else None

    def start_swat(self, dist=2.5, angle_deg=None, speed=2.0):
        """Throw the swatter at the drone from in front (within the camera's view)."""
        if self.swatter is None:
            return
        p, yaw = self.drone_pose()
        ang = self.rng.uniform(-25, 25) if angle_deg is None else angle_deg
        a = yaw - math.radians(ang)
        start = p + np.array([dist * math.cos(a), dist * math.sin(a), self.rng.uniform(-0.15, 0.15)])
        vel = (p - start) / np.linalg.norm(p - start) * speed
        self.swat = dict(pos=start, vel=vel, travelled=0.0, min_d=1e9)
        self.swatter.getField("translation").setSFVec3f(list(start))

    def _move_props(self):
        dt = self.dt_ms / 1000.0
        if self.fruit_visible and self.fruit is not None:
            f = self.fruit.getField("translation")
            p = np.array(f.getSFVec3f()) + self.fruit_vel * dt
            if self.rng.random() < 0.01:           # a person's hand moves around a bit
                ang = self.rng.uniform(0, 2 * np.pi)
                self.fruit_vel[:2] = 0.15 * np.array([math.cos(ang), math.sin(ang)])
            f.setSFVec3f(list(p))
        if self.swat is not None:
            s = self.swat
            s["pos"] = s["pos"] + s["vel"] * dt
            s["travelled"] += np.linalg.norm(s["vel"]) * dt
            d = np.linalg.norm(s["pos"] - np.array(self.gps.getValues()))
            s["min_d"] = min(s["min_d"], d)
            self.swatter.getField("translation").setSFVec3f(list(s["pos"]))
            if s["min_d"] < 0.25 or s["travelled"] > 3.5:
                self.swats.append(bool(s["min_d"] >= 0.25))
                self.swatter.getField("translation").setSFVec3f([0, 0, -30])
                self.swat = None

    def _check_crash(self):
        if not self.motors_on or self.landing or self.sv.getTime() - self.takeoff_time < 3.0:
            return
        for cp in self.node.getContactPoints(True):
            # touching anything (also the floor) while flying and not landing = crash
            if cp.getPoint()[2] > 0.15 or self.target_alt > 0.45:
                self.crashes += 1
                p = self.gps.getValues()
                self.crash_log.append(dict(t=round(self.sv.getTime(), 2), pos=[round(v, 2) for v in p],
                                           contact=[round(v, 2) for v in cp.getPoint()],
                                           cmd=[round(v, 2) for v in self.cmd.as_tuple()]))
                print("CRASH", self.crash_log[-1], flush=True)
                self.reset_to_home()
                return

    def reset_to_home(self):
        """After a crash: put the drone back at its start, hovering (tests keep going)."""
        t, r = self.home_pose
        self.node.getField("translation").setSFVec3f([t[0], t[1], 1.2])
        self.node.getField("rotation").setSFRotation(r)
        self.node.resetPhysics()
        self.target_alt = 1.2
        self.pd = self.rd = 0.0
        self.cmd = Command()
        self.just_reset = True
