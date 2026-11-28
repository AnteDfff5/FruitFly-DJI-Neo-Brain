"""Record a flight only when you ask for it (R key or --record): a video of the window
(camera + neuron activity) and a CSV with every step's inputs, neuron rates and commands."""
import csv
import os
import time
import cv2


class Recorder:
    def __init__(self, root="recordings"):
        self.root = root
        self.on = False
        self.video = self.csv = self.file = None

    def toggle(self):
        self.stop() if self.on else self.start()
        return self.on

    def start(self):
        d = os.path.join(self.root, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(d, exist_ok=True)
        self.dir = d
        self.file = open(os.path.join(d, "flight.csv"), "w", newline="")
        self.csv = None
        self.video = None
        self.on = True
        print("recording to", d)

    FPS = 20

    def write(self, canvas, info, cmd, t):
        if not self.on:
            return
        if self.video is None and canvas is not None:
            h, w = canvas.shape[:2]
            self.video = cv2.VideoWriter(os.path.join(self.dir, "flight.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, (w, h))
            self.next_t = t
        if self.video is not None and canvas is not None:
            # the video plays at 20 pictures a second: a real drone's loop is not exactly that fast, so a picture is
            # repeated or left out to keep the video in step with the clock (and with the CSV's t)
            n = 0
            while t >= self.next_t and n < 10:
                self.video.write(canvas)
                self.next_t += 1.0 / self.FPS
                n += 1
            if t - self.next_t > 1.0:                  # a long pause (e.g. waiting for the phone): do not catch up
                self.next_t = t
        row = dict(t=round(t, 3), state=info["state"], fwd=cmd.fwd, right=cmd.right, up=cmd.up, turn=cmd.yaw_rate,
                   home_x=info["home"][0], home_y=info["home"][1], events="|".join(info["events"]))
        ev, se = info.get("eyes") or {}, info.get("sense") or {}
        # what the eyes saw (obstacle signal per side, plain wall, fruit, turn measured from the picture, deg/s +
        # = right) and what the drone reported: always the same columns, empty when unknown
        row.update({k: ev.get(k) for k in ("exp_L", "exp_C", "exp_R", "blank", "fruit", "seen_turn")})
        row.update(height=info.get("height"), **{k: se.get(k) for k in ("home_dist", "video_frozen", "user_has_sticks")})
        row.update({"in_" + k: round(v, 1) for k, v in info["inputs"].items()})
        row.update({k: round(v, 1) for k, v in info["rates"].items()})
        if self.csv is None:
            self.csv = csv.DictWriter(self.file, fieldnames=list(row))
            self.csv.writeheader()
        self.csv.writerow(row)

    def stop(self):
        if self.video is not None:
            self.video.release()
        if self.file is not None:
            self.file.close()
        if self.on:
            print("recording saved in", self.dir)
        self.on = False
        self.video = self.csv = self.file = None
