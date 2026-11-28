"""Webcam as the fly's eye, no drone: hold up a red ball or swat at the camera and watch
what the fly decides (turn, dodge, land, take off). Nothing moves; the commands are shown.

A pretend drone: turn commands change a virtual heading (so steering toward a goal settles),
and land / take off switch a virtual "flying" state (so you can see it rest and take off again
when you swat at the camera)."""
import math
import time
import cv2


class WebcamBody:
    realtime = True

    def __init__(self, index=0, hfov_deg=70.0):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"could not open webcam {index}")
        self.hfov_deg = hfov_deg
        self.t0 = self.last = time.time()
        self.yaw = 0.0
        self.yaw_rate = 0.0
        self.flying = True

    def sense(self):
        ok, frame = self.cap.read()
        now = time.time()
        dt, self.last = now - self.last, now
        self.yaw -= math.radians(self.yaw_rate) * dt          # + yaw_rate = turning right
        return dict(t=now - self.t0, frame=frame if ok else None, frame_age=0.0 if ok else 1.0,
                    frame_time=now if ok else None,
                    height=None, yaw=self.yaw, yaw_rate=0.0, flying=self.flying, battery=None)

    def act(self, cmd):
        if cmd.action in ("takeoff", "takeover"):
            self.flying = True
        elif cmd.action in ("land", "stop"):
            self.flying = False
        self.yaw_rate = cmd.yaw_rate if self.flying else 0.0

    def close(self):
        self.cap.release()
