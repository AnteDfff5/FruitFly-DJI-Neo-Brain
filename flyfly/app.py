"""Main loop shared by the simulator, the real drone and the webcam:

    camera -> eyes -> nerve cord + fly brain -> drone command, every 50 ms
"""
import math
import os
import time
import numpy as np

from .brain import Brain, LESIONS
from .eyes import Eyes
from .cord import Cord
from .sound import Sound
from .recorder import Recorder


def run(body, cfg, control="brain", show=True, record=False, seconds=None, test=None, seed=0, flying_start=False, ui=None,
        lesion="none", wiring_seed=None):
    """control: 'brain' (fly brain), 'shuffled' (same neurons, random wiring), 'reflex' (no brain).
    ui: the app's window (gui.py) instead of the OpenCV window; it gets the parts to read and switch.
    lesion: a name from brain.LESIONS (those neurons are silenced). wiring_seed: which shuffled wiring."""
    brain = None
    if control in ("brain", "shuffled"):
        brain = Brain(w_syn=cfg["brain"]["w_syn"], seed=seed, shuffle=(control == "shuffled"),
                      wiring_seed=wiring_seed)
        if lesion and lesion != "none":
            brain.silence(LESIONS[lesion][1])
            print(f"lesion: {LESIONS[lesion][0]}", flush=True)
    if hasattr(body, "reseed"):                      # simulator: the ball and swatter follow the seed too
        body.reseed(seed)
    eyes = Eyes(cfg, body.hfov_deg, getattr(body, "vision_mask", None))
    cord = Cord(cfg, brain, seed=seed, mode="reflex" if control == "reflex" else "brain")
    if flying_start:                                 # webcam: pretend to fly so you can see the decisions
        cord.state, cord.why, cord.countdown = "FLY", "webcam", 0.0
    sound = Sound(cfg["sound"]["enabled"])
    rec = Recorder()
    if record:
        rec.start()
    disp = None
    if ui is not None:
        disp = ui
        ui.attach(cord=cord, eyes=eyes, sound=sound, rec=rec, brain=brain, body=body, cfg=cfg)
    elif show:
        from .display import Display
        disp = Display()
    dt_nom = cfg["brain"]["tick_ms"] / 1000.0
    # The simulator advances exactly one step per loop. A real drone does not wait for us: there we use the
    # time each loop really took, and for the eyes the time between the two camera pictures they compare.
    realtime = bool(getattr(body, "realtime", False))
    last_tick = last_frame_t = None
    ev = None
    quitting = None
    stats = dict(ticks=0, compute=[], flight_time=0.0, self_landings=0, escapes=0)
    t_start = time.perf_counter()
    try:
        while True:
            t0 = time.perf_counter()
            dt = dt_nom
            if realtime and last_tick is not None:
                dt = min(0.2, max(0.02, t0 - last_tick))
            last_tick = t0
            s = body.sense()
            if getattr(body, "just_reset", False):     # simulator put the drone back home after a crash
                cord.x = cord.y = 0.0
                cord.state, cord.escape_until, cord.flight_start = "FLY", -1.0, cord.t
                cord.turn_f = cord.avoid_f = cord.near_f = 0.0
                cord.hbd, cord.hbd_last, cord.hbd_off = None, None, False   # the way home from the distance starts again
                eyes.prev = None                       # the view jumped: no motion information
                eyes.exp[:] = 0.0
            frame = s["frame"]
            t_think = time.perf_counter()
            ft = s.get("frame_time")                   # when this picture arrived (real cameras)
            if frame is None:
                ev = None
            elif ft is None:                           # simulator: a new picture every step
                ev = eyes(frame, dt, s.get("yaw_rate", 0.0), s.get("pitch_rate", 0.0), s.get("roll_rate", 0.0))
            elif ft != last_frame_t:                   # a new picture: motion is measured over the real gap
                gap = dt if last_frame_t is None else ft - last_frame_t
                if gap > 0.3:
                    eyes.prev = None                   # too long ago to compare
                last_frame_t = ft
                gap = min(0.3, max(0.015, gap))
                ev = eyes(frame, gap, s.get("yaw_rate", 0.0), s.get("pitch_rate", 0.0), s.get("roll_rate", 0.0))
                if ev.get("yaw_rate") is not None and hasattr(body, "turned"):   # no gyro: the heading follows the picture
                    body.turned(ev["yaw_rate"], gap)
            # else: the same picture as last time - keep what the eyes reported
            cmd, info = cord.tick(s, ev, dt)
            think_ms = (time.perf_counter() - t_think) * 1000   # eyes + brain + nerve cord, without the drone/simulator
            info["psi"] = s.get("yaw", 0.0)
            info["height"] = s.get("height")                   # for the app's flight read-out
            if ev is not None:                                 # what the eyes reported (for crash reports)
                info["eyes"] = dict(exp_L=round(float(ev["exp_L"]), 2), exp_C=round(float(ev["exp_C"]), 2),
                                    exp_R=round(float(ev["exp_R"]), 2), blank=ev["blank"],
                                    fruit=ev["fruit"] is not None,
                                    seen_turn=None if ev.get("yaw_rate") is None else round(math.degrees(ev["yaw_rate"]), 1))
            info["sense"] = dict(home_dist=s.get("home_dist"), video_frozen=s.get("video_frozen"),
                                 user_has_sticks=s.get("user_has_sticks"))
            if test is not None:
                test.step(s, cord, info)
                if test.snap_due(s["t"]):
                    from .display import render
                    test.snapshot(render(frame, ev, info, cmd, (time.perf_counter() - t0) * 1000,
                                         f"crashes {body.crashes}  swats dodged {sum(body.swats)}/{len(body.swats)}"), s, info)
            body.act(cmd)
            for e in info["events"]:
                sound.play(e)
                stats["self_landings"] += e == "land_fly"
                stats["escapes"] += e == "escape"
            stats["ticks"] += 1
            stats["flight_time"] += dt if s.get("flying") else 0.0
            compute = (time.perf_counter() - t0) * 1000
            stats["compute"].append(compute)
            canvas = None
            if disp is not None:
                cord.speed_scale = disp.speed()
                extra = (f"speed {cord.speed_scale * 100:.0f}% ({cord.speed_scale * cfg['flight']['cruise']:.2f} m/s)  "
                         f"sound {'ON' if sound.enabled else 'OFF'}  fruit {'ON' if eyes.fruit_search else 'OFF'}"
                         + ("  REC" if rec.on else ""))
                if hasattr(body, "crashes"):
                    extra += f"  crashes {body.crashes}"
                if getattr(body, "status", ""):
                    extra += "  " + body.status
                canvas = disp.draw(frame, ev, info, cmd, think_ms, extra)
                k = disp.show(canvas)
                if k == "m":
                    sound.toggle()
                elif k == "b":
                    eyes.fruit_search = not eyes.fruit_search
                elif k == "r":
                    rec.toggle()
                elif k == "q":
                    quitting = time.perf_counter()
                    c2 = cord.key("space")
                elif k == "f" and hasattr(body, "show_fruit"):
                    body.show_fruit()
                elif k == "s" and hasattr(body, "start_swat"):
                    body.start_swat()
                elif k is not None:
                    c2 = cord.key(k)
                    if c2 is not None:
                        body.act(c2)
            if canvas is None and rec.on:                 # headless recording: still draw the brain panel
                from .display import render
                extra = f"crashes {body.crashes}" if hasattr(body, "crashes") else ""
                canvas = render(frame, ev, info, cmd, think_ms, extra)
            rec.write(canvas if canvas is not None else frame, info, cmd, s["t"])
            if quitting and (not s.get("flying") or time.perf_counter() - quitting > 8):
                break
            if seconds is not None and s["t"] >= seconds:
                break
            if test is not None and test.done:
                break
            if realtime:
                time.sleep(max(0.0, dt_nom - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        rec.stop()
        body.close()                      # the real drone lands itself here if still flying
        if disp is not None:
            disp.close()
    c = np.array(stats["compute"])
    stats["compute_ms_mean"] = float(c.mean()) if len(c) else 0.0
    stats["compute_ms_p95"] = float(np.percentile(c, 95)) if len(c) else 0.0
    stats["wall_s"] = time.perf_counter() - t_start
    del stats["compute"]
    return stats


class SimTest:
    """Automatic simulator test: flies for N minutes with swats and fruit appearances, then goes home.
    Counts crashes, dodged swats, fruit approaches, and how close to home it ends."""

    def __init__(self, body, minutes, seed=0):
        self.body, self.T = body, minutes * 60.0
        self.rng = np.random.default_rng(seed)
        self.done = False
        self.next_swat = 25.0
        self.next_fruit = 15.0
        self.fruit_until = None
        self.fruit_eps = []        # (closest distance to the ball, seconds it was in view)
        self.home_called = None
        self.home_err = None
        self.t = 0.0
        self.next_snap = 5.0
        self.last_p, self.path, self.moving, self.cells = None, 0.0, 0.0, set()
        self.max_dist, self.fly_time, self.escape_time = 0.0, 0.0, 0.0
        self.tick_n, self.trace = 0, []
        import collections
        self.ring = collections.deque(maxlen=60)
        self.crash_reports, self.crashes_seen = [], 0
        self.prev_cmd, self.jitter, self.jitter_side, self.jitter_n = None, 0.0, 0.0, 0
        self.snap_dir = os.path.join("results", "snapshots")

    def snap_due(self, t):
        if t >= self.next_snap:
            self.next_snap = t + 30.0
            return True
        return False

    def snapshot(self, canvas, s, info):
        import cv2
        os.makedirs(self.snap_dir, exist_ok=True)
        cv2.imwrite(os.path.join(self.snap_dir, f"t{int(s['t']):04d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
        p = s.get("pos", (0, 0, 0))
        print(f"t={s['t']:6.1f}s  state={info['state']:8s} pos=({p[0]:+6.1f},{p[1]:+6.1f},{p[2]:4.1f})  crashes={self.body.crashes} "
              f"swats={sum(self.body.swats)}/{len(self.body.swats)} fruit={len(self.fruit_eps)}", flush=True)

    def _record(self, s, cord, info):
        """Keep the last 3 s of flight; when a crash happens, save them as a crash report."""
        b = self.body
        if b.crashes > self.crashes_seen and b.crash_log:
            self.crash_reports.append(dict(crash=b.crash_log[-1], before=list(self.ring)))
            self.crashes_seen = b.crashes
            self.ring.clear()
            return
        c = cord.last_cmd
        v = s.get("vel_world") or (0.0, 0.0)
        self.ring.append(dict(t=round(s["t"], 2), pos=[round(x, 2) for x in s["pos"]], yaw=round(s["yaw"], 3),
                              vel=[round(v[0], 2), round(v[1], 2)], state=info["state"], follow=info["follow"],
                              alert=info["alert"], cmd=[round(c.fwd, 2), round(c.right, 2), round(c.up, 2), round(c.yaw_rate, 1)],
                              eyes=info.get("eyes"), inp={k: round(v, 1) for k, v in info["inputs"].items() if v},
                              out={k: round(info["rates"][k]) for k in ("DNa02_L", "DNa02_R", "DNp06_L", "DNp06_R",
                                                                       "DNp04_L", "DNp04_R", "GF_L", "GF_R", "TTMn_L", "TTMn_R")}))

    def step(self, s, cord, info):
        self._record(s, cord, info)
        b, t = self.body, s["t"]
        self.t = t
        # exploration bookkeeping (only while exploring, not while being sent home at the end)
        if self.home_called is None and s.get("flying") and not getattr(b, "just_reset", False):
            p = np.array(s["pos"][:2])
            if self.last_p is not None:
                step = float(np.linalg.norm(p - self.last_p))
                if step < 1.0:
                    self.path += step
                    self.moving += 0.05 if step / 0.05 > 0.3 else 0.0
            self.last_p = p
            self.cells.add((int(math.floor(p[0])), int(math.floor(p[1]))))
            home = np.array(b.home_pose[0][:2])
            self.max_dist = max(self.max_dist, float(np.linalg.norm(p - home)))
            self.fly_time += 0.05
            self.escape_time += 0.05 if info["state"] == "ESCAPE" else 0.0
            c = cord.last_cmd                                   # shakiness: how much the commands jump
            if self.prev_cmd is not None:
                self.jitter += abs(c.yaw_rate - self.prev_cmd[0]) / 0.05
                self.jitter_side += abs(c.right - self.prev_cmd[1]) / 0.05
                self.jitter_n += 1
            self.prev_cmd = (c.yaw_rate, c.right)
        self.tick_n += 1
        if self.tick_n % 10 == 0 or info["events"]:            # flight path for the map (every 0.5 s)
            p = s["pos"]
            ev = ",".join(e for e in info["events"] if e in ("escape", "fruit", "land_fly", "takeoff"))
            self.trace.append([round(p[0], 2), round(p[1], 2), round(p[2], 2), info["state"][0], ev])
        flying_ok = info["state"] == "FLY" and s.get("flying")
        if self.home_called is None:
            if t > self.next_swat and flying_ok and b.swat is None and self.fruit_until is None:
                b.start_swat()
                self.next_swat = t + self.rng.uniform(15, 30)
            if self.fruit_until is None and t > self.next_fruit and flying_ok:
                b.show_fruit(True, dist=self.rng.uniform(2.5, 3.5), angle_deg=self.rng.uniform(-25, 25),
                             height=self.rng.uniform(1.0, 1.8))
                self.fruit_until = t + 15.0
                self.fruit_min = 1e9
            if self.fruit_until is not None:
                d = np.linalg.norm(b.fruit_pos() - np.array(s["pos"]))
                self.fruit_min = min(self.fruit_min, d)
                if t > self.fruit_until:
                    b.show_fruit(False)
                    self.fruit_eps.append(self.fruit_min)
                    self.fruit_until = None
                    self.next_fruit = t + self.rng.uniform(25, 40)
            if t > self.T:
                if self.fruit_until is not None:
                    b.show_fruit(False)
                    self.fruit_until = None
                if info["state"] == "GROUNDED":
                    cord.key("t")
                cord.home_mode = True
                cord.home_arrived = False
                self.home_called = t
        else:
            p = np.array(s["pos"][:2])
            home = np.array(b.home_pose[0][:2])
            self.home_err = float(np.linalg.norm(p - home))
            if info.get("home_arrived") or t - self.home_called > 90:
                self.done = True

    def report(self, stats, label):
        sw = self.body.swats
        r = dict(control=label, minutes=round(self.T / 60, 1), flight_minutes=round(stats["flight_time"] / 60, 2),
                 crashes=self.body.crashes, crash_log=self.body.crash_log,
                 crashes_per_10min=round(self.body.crashes / max(stats["flight_time"] / 600, 1e-9), 2),
                 swats=len(sw), swats_dodged=int(sum(sw)),
                 fruit_shown=len(self.fruit_eps), fruit_reached_1m5=int(sum(d < 1.5 for d in self.fruit_eps)),
                 fruit_closest_m=[round(d, 2) for d in self.fruit_eps],
                 explored_m2=len(self.cells), path_m=round(self.path, 1), max_from_home_m=round(self.max_dist, 1),
                 moving_pct=round(100 * self.moving / max(self.fly_time, 1e-9)),
                 escaping_pct=round(100 * self.escape_time / max(self.fly_time, 1e-9)),
                 escapes=stats["escapes"], self_landings=stats["self_landings"],
                 turn_jitter=round(self.jitter / max(self.jitter_n, 1)), side_jitter=round(self.jitter_side / max(self.jitter_n, 1), 2),
                 home_error_m=None if self.home_err is None else round(self.home_err, 2),
                 home_seconds=None if self.home_called is None else round(self.t - self.home_called, 1),
                 compute_ms_mean=round(stats["compute_ms_mean"], 1), compute_ms_p95=round(stats["compute_ms_p95"], 1),
                 wall_minutes=round(stats["wall_s"] / 60, 1), trace=self.trace, crash_reports=self.crash_reports)
        return r
