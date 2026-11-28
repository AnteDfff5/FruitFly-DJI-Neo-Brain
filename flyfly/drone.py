"""The real drone over Wi-Fi (DJI/Ryze Tello or Tello EDU, via the djitellopy library).

Connect the laptop to the drone's Wi-Fi, then `uv run flyfly drone`.
Video is read by our own low-delay reader (no frame buffering), so the fly sees as fresh an
image as possible. Commands are velocities sent ~20 times a second; the drone's own
stabiliser (optical flow + height sensor) keeps it steady.

Conventions used everywhere in flyfly: fwd / right / up in m/s, yaw_rate in deg/s (+ = turn right),
yaw in radians counter-clockwise (+ = left), like a map.
"""
import math
import threading
import time

import numpy as np


class DroneBody:
    realtime = True
    hfov_deg = 82.6

    def __init__(self, cfg):
        from djitellopy import Tello
        self.cfg = cfg.get("drone", {})
        self.rc_per_mps = self.cfg.get("rc_per_mps", 50.0)
        self.rc_per_degps = self.cfg.get("rc_per_degps", 1.0)
        self.t = Tello()
        self.t.connect()
        print(f"drone connected, battery {self.t.get_battery()} %")
        self.t.streamoff()
        self.t.streamon()
        self.frame, self.frame_time = None, 0.0
        self.running = True
        threading.Thread(target=self._video, daemon=True).start()
        self.flying = False
        self.busy = False
        self.t0 = time.time()
        self.last_yaw, self.last_att, self.last_att_t = None, None, None
        self.rates = (0.0, 0.0, 0.0)
        self.cmd_yaw = 0.0

    def _video(self):
        import av
        while self.running:
            try:
                c = av.open("udp://@0.0.0.0:11111", timeout=(5.0, 1.0),
                            options={"fflags": "nobuffer", "flags": "low_delay", "probesize": "32768",
                                     "analyzeduration": "0"})
                for fr in c.decode(video=0):
                    self.frame = fr.to_ndarray(format="bgr24")
                    self.frame_time = time.time()
                    if not self.running:
                        break
            except Exception:
                time.sleep(0.2)

    def _blocking(self, fn, after):
        def go():
            self.busy = True
            try:
                fn()
                after()
            except Exception as e:
                print("drone:", e)
            self.busy = False
        threading.Thread(target=go, daemon=True).start()

    def sense(self):
        now = time.time()
        st = self.t.get_current_state() or {}
        yaw = -math.radians(float(st.get("yaw", 0)))          # Tello yaw is clockwise
        pitch, roll = math.radians(float(st.get("pitch", 0))), math.radians(float(st.get("roll", 0)))
        if self.last_att_t is not None and now - self.last_att_t > 0.04:
            d = now - self.last_att_t
            dyaw = (yaw - self.last_att[0] + math.pi) % (2 * math.pi) - math.pi
            meas = (-dyaw / d, (pitch - self.last_att[1]) / d, (roll - self.last_att[2]) / d)
            # the state arrives ~10x/s: blend with the commanded turn (efference copy)
            self.rates = (0.5 * meas[0] + 0.5 * math.radians(self.cmd_yaw), meas[1], meas[2])
        if self.last_att_t is None or now - self.last_att_t > 0.04:
            self.last_att, self.last_att_t = (yaw, pitch, roll), now
        tof = float(st.get("tof", 0)) / 100.0
        h = tof if 0.1 < tof < 8.0 else float(st.get("h", 0)) / 100.0
        frame = self.frame
        return dict(t=now - self.t0, frame=frame, frame_age=now - self.frame_time if frame is not None else 99.0,
                    frame_time=self.frame_time if frame is not None else None,
                    height=h, yaw=yaw, yaw_rate=self.rates[0], pitch_rate=self.rates[1], roll_rate=self.rates[2],
                    vel_world=None, battery=float(st.get("bat", 100)), flying=self.flying)

    def act(self, cmd):
        if cmd.action == "stop":
            self.t.emergency()
            self.flying = False
            return
        if cmd.action in ("takeoff", "takeover") and not self.busy:
            self._blocking(self.t.takeoff, lambda: setattr(self, "flying", True))
            return
        if cmd.action == "land" and not self.busy:
            self.t.send_rc_control(0, 0, 0, 0)
            self._blocking(self.t.land, lambda: setattr(self, "flying", False))
            return
        if self.flying and not self.busy:
            k, ky = self.rc_per_mps, self.rc_per_degps
            lr, fb, ud, yw = (int(np.clip(v, -100, 100)) for v in
                              (cmd.right * k, cmd.fwd * k, cmd.up * k, cmd.yaw_rate * ky))
            self.cmd_yaw = cmd.yaw_rate
            self.t.send_rc_control(lr, fb, ud, yw)

    def close(self):
        try:
            if self.flying:
                self.t.send_rc_control(0, 0, 0, 0)
                self.t.land()
        finally:
            self.running = False
            self.t.streamoff()
            self.t.end()
